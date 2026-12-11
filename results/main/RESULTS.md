# Results

Split: pseudo_user (salt `finsent-user-t1v2`). Posts: train 73,089 / val 12,466 / test 20,909. Labeled: train 12,533 / val 1,997 / test 4,024. Author clusters: 6,547. Test AUC is the mean over training seeds of single-run AUC on the labeled test posts; intervals come from a two-level bootstrap over authors and seeds. The budget `all` is every labeled training post (12533).

## Main comparisons (Holm correction over 16 comparisons, δ = 0.01)

A > B / A < B: Holm-adjusted p < 0.05; equivalent: the 90 % interval lies inside ±δ; otherwise not significant.

| # | Group | Comparison (A vs B) | N | ΔAUC | 95 % CI | p (Holm) | Result |
|---|---|---|---|---|---|---|---|
| 1 | Weak pre-training | two-stage vs supervised (text) | 250 | +0.017 | [-0.016, +0.044] | 1.000 | not significant |
| 2 | Weak pre-training | two-stage vs supervised (text) | 1k | +0.026 | [-0.001, +0.052] | 0.767 | not significant |
| 3 | Weak pre-training | two-stage vs supervised (text) | all | +0.011 | [-0.006, +0.029] | 1.000 | not significant |
| 4 | Source of the gain | teacher target vs shuffled target | 1k | +0.007 | [-0.016, +0.032] | 1.000 | not significant |
| 5 | Source of the gain | teacher target vs DAPT | 1k | +0.005 | [-0.016, +0.028] | 1.000 | not significant |
| 6 | Source of the gain | PCA weights vs teacher mean | 1k | -0.004 | [-0.019, +0.011] | 1.000 | not significant |
| 7 | Source of the gain | PCA weights vs best single teacher | 1k | -0.008 | [-0.022, +0.005] | 1.000 | not significant |
| 8 | Metadata | text + metadata vs text (supervised) | 250 | +0.018 | [-0.013, +0.052] | 1.000 | not significant |
| 9 | Metadata | text + metadata vs text (supervised) | 1k | +0.051 | [+0.022, +0.083] | 0.016 | A > B |
| 10 | Metadata | text + metadata vs text (supervised) | all | +0.003 | [-0.016, +0.023] | 1.000 | not significant |
| 11 | Autoencoder | reconstruction loss vs none | 1k | +0.003 | [-0.009, +0.016] | 1.000 | not significant |
| 12 | Autoencoder | + unlabeled reconstruction vs labeled only | 250 | +0.013 | [-0.005, +0.031] | 1.000 | not significant |
| 13 | Autoencoder | + unlabeled reconstruction vs labeled only | 1k | +0.002 | [-0.014, +0.018] | 1.000 | not significant |
| 14 | Full system | full system vs best baseline | 250 | +0.028 | [-0.006, +0.059] | 1.000 | not significant |
| 15 | Full system | full system vs best baseline | 1k | +0.033 | [+0.005, +0.058] | 0.280 | not significant |
| 16 | Full system | full system vs best baseline | all | +0.051 | [+0.016, +0.083] | 0.045 | A > B |

![Main comparisons](figures/comparisons.png)

Best model and best baseline are chosen per budget on in-budget validation AUC: Two-stage, text + metadata vs TF-IDF + teacher scores + LR.

## Test AUC by label budget

Mean ± standard deviation over training seeds; bold: highest in the column.

| Model | 100 | 250 | 500 | 1k | 2.5k | 5k | 10k | all |
|---|---|---|---|---|---|---|---|---|
| *Neural models (FinBERT)* | | | | | | | | |
| Supervised, text | 0.601 ± 0.034 | 0.644 ± 0.022 | 0.653 ± 0.024 | 0.672 ± 0.025 | 0.696 ± 0.035 | 0.734 ± 0.014 | 0.762 ± 0.015 | 0.791 ± 0.009 |
| Supervised, text + metadata | 0.637 ± 0.028 | 0.663 ± 0.019 | 0.702 ± 0.011 | 0.723 ± 0.001 | 0.745 ± 0.010 | 0.766 ± 0.006 | 0.783 ± 0.012 | 0.794 ± 0.010 |
| Semi-supervised, text + metadata | 0.642 ± 0.039 | 0.675 ± 0.017 | 0.684 ± 0.019 | 0.725 ± 0.013 | 0.737 ± 0.016 | 0.763 ± 0.010 | 0.782 ± 0.002 | 0.799 ± 0.015 |
| Two-stage, text | 0.638 ± 0.036 | 0.661 ± 0.023 | 0.675 ± 0.019 | 0.698 ± 0.007 | 0.739 ± 0.015 | 0.770 ± 0.014 | 0.790 ± 0.009 | 0.802 ± 0.013 |
| Two-stage, text + metadata | 0.670 ± 0.039 | **0.710 ± 0.028** | **0.722 ± 0.010** | **0.751 ± 0.005** | **0.779 ± 0.011** | **0.788 ± 0.008** | **0.812 ± 0.011** | **0.826 ± 0.006** |
| *Baselines trained on the budget* | | | | | | | | |
| TF-IDF + LR | 0.543 ± 0.038 | 0.573 ± 0.028 | 0.606 ± 0.018 | 0.640 ± 0.016 | 0.684 ± 0.016 | 0.713 ± 0.011 | 0.731 ± 0.021 | 0.743 ± 0.015 |
| NB-SVM | 0.499 ± 0.024 | 0.527 ± 0.019 | 0.534 ± 0.022 | 0.554 ± 0.024 | 0.600 ± 0.016 | 0.636 ± 0.023 | 0.675 ± 0.012 | 0.690 ± 0.012 |
| Linear SVM | 0.541 ± 0.040 | 0.574 ± 0.031 | 0.605 ± 0.018 | 0.639 ± 0.016 | 0.686 ± 0.015 | 0.711 ± 0.008 | 0.730 ± 0.021 | 0.740 ± 0.011 |
| Metadata + LR | 0.569 ± 0.046 | 0.592 ± 0.037 | 0.622 ± 0.021 | 0.639 ± 0.021 | 0.668 ± 0.011 | 0.677 ± 0.009 | 0.680 ± 0.011 | 0.684 ± 0.006 |
| Metadata + LightGBM | 0.534 ± 0.035 | 0.544 ± 0.024 | 0.569 ± 0.025 | 0.580 ± 0.011 | 0.614 ± 0.015 | 0.630 ± 0.030 | 0.646 ± 0.013 | 0.663 ± 0.009 |
| TF-IDF + metadata + LR | 0.572 ± 0.048 | 0.599 ± 0.031 | 0.632 ± 0.022 | 0.666 ± 0.017 | 0.697 ± 0.014 | 0.718 ± 0.014 | 0.732 ± 0.014 | 0.742 ± 0.011 |
| Teacher scores + LR | 0.658 ± 0.035 | 0.673 ± 0.010 | 0.675 ± 0.010 | 0.682 ± 0.003 | 0.682 ± 0.002 | 0.683 ± 0.002 | 0.684 ± 0.002 | 0.685 ± 0.001 |
| TF-IDF + teacher scores + LR | 0.660 ± 0.032 | 0.681 ± 0.016 | 0.688 ± 0.013 | 0.718 ± 0.012 | 0.740 ± 0.010 | 0.756 ± 0.007 | 0.768 ± 0.013 | 0.776 ± 0.011 |
| Self-training (TF-IDF + LR) | 0.542 ± 0.036 | 0.571 ± 0.024 | 0.603 ± 0.015 | 0.640 ± 0.015 | 0.683 ± 0.016 | 0.713 ± 0.011 | 0.731 ± 0.022 | 0.743 ± 0.015 |
| *Zero-shot (no labels)* | | | | | | | | |
| Twitter-RoBERTa | **0.680** | 0.680 | 0.680 | 0.680 | 0.680 | 0.680 | 0.680 | 0.680 |
| FinBERT | 0.638 ± 0.000 | 0.638 ± 0.000 | 0.638 ± 0.000 | 0.638 | 0.638 | 0.638 | 0.638 | 0.638 |
| VADER | 0.545 ± 0.000 | 0.545 ± 0.000 | 0.545 ± 0.000 | 0.545 | 0.545 | 0.545 | 0.545 | 0.545 |
| Teacher ensemble, PCA weights | 0.654 | 0.654 | 0.654 | 0.654 | 0.654 | 0.654 | 0.654 | 0.654 |
| Teacher ensemble, mean | 0.652 | 0.652 | 0.652 | 0.652 | 0.652 | 0.652 | 0.652 | 0.652 |

![Test AUC by label budget](figures/label_efficiency.png)

## Controls, ablations and re-selection

| Model | N | Test AUC |
|---|---|---|
| Two-stage, text (teacher-mean target) | 1k | 0.701 ± 0.011 |
| Two-stage, text (single-teacher target) | 1k | 0.706 ± 0.006 |
| Two-stage, text (shuffled target) | 1k | 0.691 ± 0.012 |
| Two-stage, text (DAPT) | 1k | 0.692 ± 0.011 |
| Two-stage, text (teacher-mean target) | 250 | 0.658 ± 0.028 |
| Two-stage, text (single-teacher target) | 250 | 0.671 ± 0.028 |
| Two-stage, text (shuffled target) | 250 | 0.638 ± 0.018 |
| Two-stage, text (DAPT) | 250 | 0.653 ± 0.016 |
| Supervised, text + metadata (no reconstruction loss) | 1k | 0.720 ± 0.011 |
| Supervised, text + metadata (no input masking) | 1k | 0.728 ± 0.008 |
| Supervised, text + metadata (masking 0.3) | 1k | 0.725 ± 0.007 |
| Supervised, text + metadata (metadata pre-training) | 1k | 0.727 ± 0.014 |
| Supervised, text (selected on large validation) | 250 | 0.628 ± 0.018 |
| Supervised, text (selected on large validation) | 1k | 0.672 ± 0.025 |
| Supervised, text (selected on large validation) | all | 0.788 ± 0.011 |
| Two-stage, text (selected on large validation) | 250 | 0.686 ± 0.024 |
| Two-stage, text (selected on large validation) | 1k | 0.710 ± 0.010 |
| Two-stage, text (selected on large validation) | all | 0.799 ± 0.011 |
| Supervised, text + metadata (selected on large validation) | 250 | 0.687 ± 0.013 |
| Supervised, text + metadata (selected on large validation) | 1k | 0.724 ± 0.008 |
| Supervised, text + metadata (selected on large validation) | all | 0.787 ± 0.010 |

## Best model and baseline per budget (chosen on in-budget validation AUC)

| Budget | Best model | Best baseline |
|---|---|---|
| 100 | Two-stage, text + metadata | TF-IDF + teacher scores + LR |
| 250 | Two-stage, text + metadata | TF-IDF + teacher scores + LR |
| 500 | Two-stage, text + metadata | TF-IDF + teacher scores + LR |
| 1k | Two-stage, text + metadata | TF-IDF + teacher scores + LR |
| 2.5k | Two-stage, text + metadata | TF-IDF + teacher scores + LR |
| 5k | Two-stage, text + metadata | TF-IDF + teacher scores + LR |
| 10k | Two-stage, text + metadata | TF-IDF + teacher scores + LR |
| all | Two-stage, text + metadata | TF-IDF + teacher scores + LR |

## Additional comparisons (outside the Holm correction)

| A | B | N | ΔAUC | 95 % CI |
|---|---|---|---|---|
| Two-stage, text (selected on large validation) | Supervised, text (selected on large validation) | 250 | +0.058 | [+0.028, +0.088] |
| Two-stage, text (selected on large validation) | Supervised, text (selected on large validation) | 1k | +0.038 | [+0.007, +0.068] |
| Two-stage, text (selected on large validation) | Supervised, text (selected on large validation) | all | +0.010 | [-0.009, +0.032] |
| Supervised, text + metadata (selected on large validation) | Supervised, text (selected on large validation) | 250 | +0.060 | [+0.039, +0.082] |
| Supervised, text + metadata (selected on large validation) | Supervised, text (selected on large validation) | 1k | +0.053 | [+0.026, +0.081] |
| Supervised, text + metadata (selected on large validation) | Supervised, text (selected on large validation) | all | -0.001 | [-0.027, +0.025] |
| Supervised, text + metadata (no input masking) | Supervised, text + metadata | 1k | +0.005 | [-0.009, +0.019] |
| Supervised, text + metadata (masking 0.3) | Supervised, text + metadata | 1k | +0.002 | [-0.007, +0.011] |
| Supervised, text + metadata (metadata pre-training) | Supervised, text + metadata | 1k | +0.004 | [-0.016, +0.021] |
| Two-stage, text + metadata | Supervised, text + metadata | 100 | +0.033 | [+0.002, +0.061] |
| Two-stage, text + metadata | Supervised, text + metadata | 250 | +0.047 | [+0.016, +0.075] |
| Two-stage, text + metadata | Supervised, text + metadata | 500 | +0.021 | [+0.001, +0.040] |
| Two-stage, text + metadata | Supervised, text + metadata | 1k | +0.028 | [+0.005, +0.050] |
| Two-stage, text + metadata | Supervised, text + metadata | 2.5k | +0.033 | [+0.010, +0.053] |
| Two-stage, text + metadata | Supervised, text + metadata | 5k | +0.023 | [+0.009, +0.034] |
| Two-stage, text + metadata | Supervised, text + metadata | 10k | +0.029 | [+0.013, +0.045] |
| Two-stage, text + metadata | Supervised, text + metadata | all | +0.032 | [+0.017, +0.047] |
| Two-stage, text | Two-stage, text (shuffled target) | 250 | +0.024 | [-0.008, +0.052] |
| Two-stage, text | Two-stage, text (DAPT) | 250 | +0.008 | [-0.016, +0.034] |
| Two-stage, text | Two-stage, text (teacher-mean target) | 250 | +0.003 | [-0.006, +0.014] |
| Two-stage, text | Two-stage, text (single-teacher target) | 250 | -0.009 | [-0.024, +0.005] |
