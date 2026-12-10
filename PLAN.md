# Tier-1 evaluation plan

Status: **v4** (2026-12-07). v3 was fixed before any Tier-1 run and executed as **Tier-1 v1**; after its single
test scoring a validation flaw was found, and **Tier-1 v2** reruns the protocol with that one correction on a fresh
partition (§11). Tier-1 v2 finished on 2026-12-08 and its test split was scored once on 2026-12-10. δ = 0.01. The export
has no posting time, so no temporal split is possible.

## 0. What has already been seen

Earlier rounds (main comparison, label efficiency, ablations, learning-rate tuning on the text-hash split;
main comparison and tuning on a user-disjoint split) were evaluated on their test sets, and the design of
this plan was influenced by those results. To limit adaptive overfitting, Tier 1 uses a **new user-disjoint
partition** (new salt) whose test set has never been scored (§2), and results on the earlier splits are
labelled "previously viewed" wherever they are reported. The Tier-1 v1 test split (salt `finsent-user-t1`) was scored
once on 2026-12-07; v2 uses a new partition (§11).

## 1. Claims under test

| ID | Claim | Type |
|---|---|---|
| H1 | Pre-training on the teacher-ensemble target (weak stage) improves stance classification over supervised training from the same encoder, at least when labels are scarce. | confirmatory |
| H2 | The H1 gain comes from the teacher signal, not from extra in-domain text exposure or extra optimisation steps. | confirmatory |
| H3 | The PCA-weighted ensemble is a better weak target than the mean or the best single teacher. | confirmatory |
| H4 | User metadata improves over text only. | confirmatory |
| H5 | The metadata autoencoder components (reconstruction loss, input masking, reconstruction on unlabeled posts) improve the multimodal model. | confirmatory |
| H6 | The full system beats the strongest baseline under a matched tuning budget. | confirmatory |
| D1 | How each gain depends on the label budget (curves over all budgets). | descriptive |
| D2 | Within-user vs cross-user generalisation gap (text-hash vs user-disjoint split). | descriptive |

A claim is reported as **supported**, **not supported** (equivalence shown, §8) or **inconclusive**.

## 2. Splits

- **Primary:** user-disjoint, 70/10/20 by pseudo-user, new salt `finsent-user-t1`.
- **Pseudo-user key** (decided by a diagnostic run that only reads the training/validation partition sizes, before any Tier-1 model is trained):
  - `K_cons`: profile categorical fields + asset-class flags (no activity counts, which can change over time for one user).
  - `K_full`: `K_cons` + activity counts (current key).
  - Rule: use `K_cons`; any `K_cons` cluster holding more than 2 % of all posts (e.g. the all-fields-missing pattern) is split further by `K_full`. Report the cluster-size distribution of the resulting key.
- **Secondary:** text-hash split, only to replicate the final configurations (D2).
- **Evaluation set:** test posts with a self-reported stance. The test split is read only by the final aggregation (§10), which refuses to run until every planned run exists.

## 3. Label budgets

- N ∈ {100, 250, 500, 1k, 2.5k, 5k, 10k, all} labeled posts, drawn class-stratified (proportional) from the training split,
  re-drawn for every seed and nested across budgets within a seed (each budget is a prefix of one per-seed permutation).
- **Validation lives inside the budget and is author-disjoint (v2):** per seed, the training split's authors are
  shuffled and a prefix holding 20 % of its labeled posts forms the validation-author pool; a budget of N posts
  takes 0.8 N from the other authors (training) and 0.2 N from that pool (validation, at least one post per class).
  (v1 split the budget post by post, so authors appeared on both sides — §11.) The large validation split is used
  only for the oracle-selection sensitivity analysis (§9).
- Unlabeled pool (weak stage, semi-supervised reconstruction, unsupervised preprocessing): text and metadata of all training-split posts, so that one weak-stage model can be shared across budgets. Labels outside the budget are never read; validation/test posts are never in the pool.
- Seeds: 10 for N ≤ 500, 5 otherwise. Selection seeds (0–1) and final seeds (10–19) are disjoint. Final seed s uses weak-stage model 10 + (s mod 5).

## 4. Methods (encoder: FinBERT; other encoders are Tier 2)

| Family | Description |
|---|---|
| `sup_text` | supervised fine-tuning, text only |
| `sup_multimodal` | supervised, text + metadata autoencoder (reconstruction on labeled posts only) |
| `sup_multimodal_ss` | as above, reconstruction loss also on unlabeled posts (mixed batches; classification loss on labeled posts only) |
| `twostage_text` | weak stage → supervised, text only |
| `twostage_multimodal` | weak stage → supervised, text + metadata |

Fixed design choices:
- Both stages of a two-stage model use the same fine-tuning mode (LoRA or full); PCA-target stage-1 models exist in both modes.
- Stage 1 (all targets, and DAPT) uses one fixed label-free recipe: 2 epochs over the training posts, batch 64,
  learning rate 5e-4 (LoRA) / 5e-5 (full), no early stopping, last checkpoint.
- Stage 2 transfers the text encoder (and metadata encoder) and **re-initialises the classification head**.
- One weak-stage model per (target, mode, seed), shared across label budgets.

Weak-stage variants (for H1–H3; `twostage_text` only):

| Variant | Stage-1 objective |
|---|---|
| `pca` | MSE to the PCA-weighted teacher ensemble |
| `mean` | MSE to the mean of the three teachers |
| `single` | MSE to the teacher with the largest PCA weight (chosen without labels) |
| `shuffled` | MSE to the PCA target permuted across training posts (same marginal distribution, no signal) |
| `dapt` | masked-language-model training (15 % masking, 80/10/10) on the same posts, same steps and learning rate; the MLM head is taken from `bert-base-uncased` if the FinBERT checkpoint lacks one, and is trainable |

## 5. Baselines

All baselines see the same label budget and the same in-budget validation split.
Unsupervised preprocessing (TF-IDF vocabulary/IDF, metadata scaling) is fit on the unlabeled pool, as for the neural models.

| Group | Baselines |
|---|---|
| no labels | three teachers (zero-shot), PCA ensemble, mean ensemble |
| labels only | TF-IDF + LR, NB-SVM, linear SVM, metadata LR, metadata LightGBM, TF-IDF + metadata LR |
| labels + teacher signal | LR on the three teacher scores (stacking); TF-IDF + teacher scores LR |
| labels + unlabeled text | self-training: TF-IDF + LR, one round of pseudo-labels on unlabeled posts above a validation-chosen confidence |
| reference | user prior (training-split stance rate of the author; text-hash split only, D2) |

Baselines choose their hyperparameters per run on the in-budget validation set (neural configurations are fixed
across final seeds from the selection seeds), which again favours the baselines. Self-training uses a seeded pool of
20,000 unlabeled training posts and τ ∈ {0.9, 0.95, 0.99}. The PCA weights, the metadata scaling and the TF-IDF
vocabularies are refit on the Tier-1 training split.

The two "teacher signal" baselines test whether pre-training on teacher targets beats simply feeding the
teacher scores to a classifier; the self-training baseline gives semi-supervised methods a semi-supervised comparator.

## 6. Training and tuning

Common: same maximum training length for every configuration of a family (no epoch count tied to a
learning rate), AdamW, linear warm-up. For N > 1k: batch 64, at most 8 epochs, validation after every epoch,
early stopping with patience 2 on in-budget validation AUC, best checkpoint restored.
For N ≤ 1k early stopping is replaced by a fixed schedule of min(300 steps, 20 epochs) at batch 16, last checkpoint,
because a validation set of 20–200 posts is too noisy to stop on.

**Full labels — equal trial budget: 8 configurations per neural family.**

| Stage | All families | `*_text` | `*_multimodal`, `*_ss` |
|---|---|---|---|
| A (4) | LoRA {5e-4, 1e-3}, full {5e-5, 1e-4} | | |
| B (4, at the stage-A winner) | | weight decay {0, 0.1} × head dropout {0.1, 0.3} | α ∈ {0.03, 0.3, 1, 3} (stage A uses α = 0.1, mask 0.15) |

**Other budgets:** 4 configurations per family = the two best LoRA and the two best full-fine-tuning
learning rates from the full-label search (by validation), stage-B values fixed at the full-label winner.

Selection: mean in-budget validation AUC over selection seeds 0–1. Linear baselines get grids at least as
large (C, n-gram range, min_df; LightGBM: leaves, learning rate, rounds), so any imbalance favours the baselines.
The "best baseline" in H6 is chosen by validation AUC, not test AUC.

## 7. Ablations for H5 (at the selected `sup_multimodal` configuration)

α = 0 vs selected α; mask ∈ {0, 0.15, 0.3}; `sup_multimodal_ss` vs `sup_multimodal`; metadata pre-training (5 epochs) vs none.

## 8. Statistics

- Primary metric: test AUC. Macro-F1 and balanced accuracy (validation-chosen threshold) are reported but not tested.
- Estimand: the mean over seeds of single-run test AUC. (Not the AUC of seed-averaged scores: at a budget every seed
  draws different labels, so averaging scores would pool several budgets' worth of labels.)
- Uncertainty: two-level bootstrap — resample authors (clusters) and seeds; seeds are drawn jointly for A and B when both
  ran on the same seeds (same label subsets); 2000 resamples; percentile 95 % CIs.
- **Smallest effect of interest δ = 0.01 AUC.** "Not supported" requires the 90 % CI inside (−δ, +δ) (equivalence, TOST); "supported" requires a Holm-adjusted p < 0.05 and a positive difference ("contradicted" if negative); otherwise "inconclusive".
  Rationale: earlier post-level paired CIs had half-widths of ≈ 0.006–0.01; cluster resampling widens them, so a margin of 0.005 could never be met and every null would be inconclusive by construction.
- Holm correction over the confirmatory family below (16 tests). Curves over all budgets (D1) are descriptive and not tested.

## 9. Confirmatory comparisons (Δ = test AUC, A − B)

| # | Claim | A | B | N |
|---|---|---|---|---|
| 1–3 | H1 | `twostage_text` (pca) | `sup_text` | 250, 1k, all |
| 4–5 | H2 | `twostage_text` (pca) | `twostage_text` (shuffled) / (dapt) | 1k |
| 6–7 | H3 | `twostage_text` (pca) | (mean) / (single) | 1k |
| 8–10 | H4 | `sup_multimodal` | `sup_text` | 250, 1k, all |
| 11 | H5 | `sup_multimodal` (selected α) | α = 0 | 1k |
| 12–13 | H5 | `sup_multimodal_ss` | `sup_multimodal` | 250, 1k |
| 14–16 | H6 | best neural system (by validation) | best baseline (by validation) | 250, 1k, all |

The control and ablation runs reuse the configuration selected for `twostage_text` / `sup_multimodal` at N = 1k (tuned for
the PCA target and the selected α, which slightly favours them).

Sensitivity analyses (not tested): oracle selection — configurations chosen on the large validation split instead of the
in-budget one (early stopping unchanged; extra final runs only where the choice differs) — for comparisons 1–3 and 8–10;
the other H5 ablations (mask 0 / 0.3, metadata pre-training); `twostage_multimodal` − `sup_multimodal` at every budget;
H1, H4 and H6 on the text-hash split (D2).

## 10. Execution order

1. Pseudo-user diagnostic → fix the key (no models).
2. Baselines (CPU).
3. Weak-stage models (all variants, both modes, seeds 0–1 and 10–14).
4. Full-label tuning → other-budget tuning (validation only).
5. Final runs with seeds 10–19, ablations.
6. One final aggregation that reads the test split; then the text-hash replication.

Commands: `finsent protocol --config CFG diagnose | baselines | weak | tune_a | tune_b | tune_budgets | final | controls |
ablations | oracle | report` (equivalently `scripts/tier1.py`; see `notebooks/colab.ipynb`). Only `report` reads test
predictions; before it, runs print validation AUC only.

Estimated A100 time ≈ 11 h (stage-1 models ≈ 2.5 h, tuning ≈ 4 h, final runs, controls and ablations ≈ 3 h,
replication ≈ 1.5 h; baselines run on the CPU in parallel).

## 11. Deviations log

| Date | Change | Reason |
|---|---|---|
| 2026-12-07 | Tier-1 v1 completed (salt `finsent-user-t1`, in-budget validation split post by post) and its test split scored once. Its results are kept and reported as v1. | — |
| 2026-12-07 | **Flaw found after v1 scoring:** the in-budget validation posts shared authors with the budget's training posts, while the test split is author-disjoint, so validation rewarded memorizing authors (e.g. metadata-only LightGBM: in-budget validation AUC 0.909 vs test 0.628; it was picked as the H6 "best baseline" at N = all, making v1 comparison 16 invalid). | design error |
| 2026-12-07 | **v2:** in-budget validation is author-disjoint (`budget_val_by: author`): per seed, a share of the training split's authors holding 20 % of its labeled posts supplies the validation posts; budgets stay stratified and nested. Nothing else changes (grids, seeds, budgets, the 16 confirmatory tests, δ). | fixes the flaw above |
| 2026-12-07 | v2 uses a new partition (salt `finsent-user-t1v2`) whose test split has never been scored; stage-1 models are retrained on its training split. | the v1 test split has been seen |
| 2026-12-07 | Exploratory, not in the Holm family: the H2/H3 controls are also run at N = 250 (`extra_control_budgets`), compared in the sensitivity table. | added after seeing v1, where the H1 gain appeared at N = 250 but not at N = 1k |
| 2026-12-07 | Hardware change mid-run: v2 started on an A100; the A100 runtime was reclaimed after 15 of 28 stage-1 (weak) models, and A100, G4 and H100 were then unavailable, so v2 continues on an NVIDIA L4 (same code, f367486). Finished models are not retrained. GPU type can change floating-point results slightly; it does not change the protocol. | availability |
| 2026-12-10 | Tier-1 v2 completed (every planned run present) and its test split scored once; results in `results/tier1_v2/`. The text-hash replication (D2, step 6 of §10) has not been run. | — |
| 2026-12-10 | Code reorganized for release: the exploratory pipeline of the earlier rounds was removed (it remains at the git tag `exploratory-final`), modules were renamed and documented, and a single CLI replaced the scripts. No algorithm, setting, seed or on-disk format changed: on synthetic data, every protocol output (metrics, predictions, stage-1 weights, selections, report tables and figure) is identical before and after, apart from timing fields and the recorded commit hash. | release |
| 2026-12-10 | After the reorganization, the v2 report was regenerated from the stored predictions with the released code (commit 7224f63, CPU runtime). Every report table (`confirmatory.csv`, `sensitivity.csv`, `summary.csv`, `runs.csv`), `RESULTS_T1.md` and the figure are identical to the original report; in `manifest.json` only the refitted PCA weights and explained-variance ratios differ, at about the 16th significant digit (different CPU). | check of the release |

## 12. Known limitations

Single dataset; labels are self-reported stance rather than annotated sentiment; author identity is approximated;
no temporal split (posting time is not used); FinBERT only in Tier 1; the PCA ensemble and the mean are highly correlated,
so H3 has limited power by design.
