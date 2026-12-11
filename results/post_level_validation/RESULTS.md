# Results

Split: pseudo_user (salt `finsent-user-t1`). Posts: train 70,692 / val 14,709 / test 21,063. Labeled: train 12,155 / val 2,393 / test 4,006. Author clusters: 6,547. Test AUC is the mean over training seeds of single-run AUC on the labeled test posts; intervals come from a two-level bootstrap over authors and seeds. The budget `all` is every labeled training post (12155).

## Main comparisons (Holm correction over 16 comparisons, δ = 0.01)

A > B / A < B: Holm-adjusted p < 0.05; equivalent: the 90 % interval lies inside ±δ; otherwise not significant.

| # | Group | Comparison (A vs B) | N | ΔAUC | 95 % CI | p (Holm) | Result |
|---|---|---|---|---|---|---|---|
| 1 | Weak pre-training | two-stage vs supervised (text) | 250 | +0.082 | [+0.060, +0.105] | 0.000 | A > B |
| 2 | Weak pre-training | two-stage vs supervised (text) | 1k | +0.002 | [-0.021, +0.025] | 1.000 | not significant |
| 3 | Weak pre-training | two-stage vs supervised (text) | all | +0.018 | [+0.004, +0.032] | 0.228 | not significant |
| 4 | Source of the gain | teacher target vs shuffled target | 1k | +0.007 | [-0.016, +0.031] | 1.000 | not significant |
| 5 | Source of the gain | teacher target vs DAPT | 1k | -0.013 | [-0.030, +0.003] | 1.000 | not significant |
| 6 | Source of the gain | PCA weights vs teacher mean | 1k | +0.000 | [-0.014, +0.013] | 1.000 | not significant |
| 7 | Source of the gain | PCA weights vs best single teacher | 1k | +0.016 | [-0.003, +0.035] | 1.000 | not significant |
| 8 | Metadata | text + metadata vs text (supervised) | 250 | +0.041 | [+0.015, +0.068] | 0.039 | A > B |
| 9 | Metadata | text + metadata vs text (supervised) | 1k | +0.025 | [+0.012, +0.038] | 0.014 | A > B |
| 10 | Metadata | text + metadata vs text (supervised) | all | +0.006 | [-0.013, +0.024] | 1.000 | not significant |
| 11 | Autoencoder | reconstruction loss vs none | 1k | -0.001 | [-0.012, +0.010] | 1.000 | not significant |
| 12 | Autoencoder | + unlabeled reconstruction vs labeled only | 250 | +0.015 | [-0.004, +0.033] | 1.000 | not significant |
| 13 | Autoencoder | + unlabeled reconstruction vs labeled only | 1k | -0.000 | [-0.012, +0.012] | 1.000 | equivalent |
| 14 | Full system | full system vs best baseline | 250 | -0.006 | [-0.036, +0.022] | 1.000 | not significant |
| 15 | Full system | full system vs best baseline | 1k | +0.004 | [-0.026, +0.030] | 1.000 | not significant |
| 16 | Full system | full system vs best baseline | all | +0.202 | [+0.151, +0.251] | 0.000 | A > B |

![Main comparisons](figures/comparisons.png)

Best model and best baseline are chosen per budget on in-budget validation AUC: Two-stage, text + metadata vs Metadata + LightGBM; Two-stage, text + metadata vs TF-IDF + teacher scores + LR.

## Test AUC by label budget

Mean ± standard deviation over training seeds; bold: highest in the column.

| Model | 100 | 250 | 500 | 1k | 2.5k | 5k | 10k | all |
|---|---|---|---|---|---|---|---|---|
| *Neural models (FinBERT)* | | | | | | | | |
| Supervised, text | 0.624 ± 0.064 | 0.618 ± 0.040 | 0.694 ± 0.023 | 0.719 ± 0.015 | 0.750 ± 0.006 | 0.772 ± 0.009 | 0.794 ± 0.006 | 0.805 ± 0.007 |
| Supervised, text + metadata | 0.643 ± 0.056 | 0.659 ± 0.034 | 0.714 ± 0.018 | 0.744 ± 0.011 | 0.769 ± 0.010 | 0.792 ± 0.006 | 0.810 ± 0.010 | 0.810 ± 0.013 |
| Semi-supervised, text + metadata | 0.626 ± 0.047 | 0.674 ± 0.040 | 0.716 ± 0.019 | 0.743 ± 0.017 | 0.777 ± 0.003 | 0.785 ± 0.014 | 0.807 ± 0.008 | 0.812 ± 0.003 |
| Two-stage, text | 0.641 ± 0.055 | 0.700 ± 0.035 | 0.701 ± 0.027 | 0.721 ± 0.017 | 0.773 ± 0.009 | 0.792 ± 0.009 | 0.812 ± 0.004 | 0.823 ± 0.003 |
| Two-stage, text + metadata | 0.659 ± 0.061 | 0.707 ± 0.028 | **0.741 ± 0.017** | **0.749 ± 0.015** | **0.800 ± 0.004** | **0.798 ± 0.008** | **0.825 ± 0.004** | **0.830 ± 0.010** |
| *Baselines trained on the budget* | | | | | | | | |
| TF-IDF + LR | 0.552 ± 0.026 | 0.594 ± 0.030 | 0.616 ± 0.025 | 0.655 ± 0.013 | 0.686 ± 0.016 | 0.711 ± 0.015 | 0.739 ± 0.004 | 0.745 ± 0.005 |
| NB-SVM | 0.529 ± 0.018 | 0.556 ± 0.022 | 0.577 ± 0.023 | 0.605 ± 0.023 | 0.647 ± 0.016 | 0.675 ± 0.022 | 0.720 ± 0.008 | 0.732 ± 0.007 |
| Linear SVM | 0.551 ± 0.024 | 0.592 ± 0.030 | 0.612 ± 0.023 | 0.652 ± 0.014 | 0.683 ± 0.016 | 0.707 ± 0.012 | 0.735 ± 0.008 | 0.744 ± 0.005 |
| Metadata + LR | 0.549 ± 0.048 | 0.599 ± 0.040 | 0.628 ± 0.024 | 0.649 ± 0.015 | 0.671 ± 0.012 | 0.663 ± 0.017 | 0.650 ± 0.009 | 0.651 ± 0.008 |
| Metadata + LightGBM | 0.551 ± 0.057 | 0.579 ± 0.039 | 0.582 ± 0.041 | 0.595 ± 0.032 | 0.620 ± 0.027 | 0.626 ± 0.028 | 0.625 ± 0.021 | 0.628 ± 0.011 |
| TF-IDF + metadata + LR | 0.553 ± 0.050 | 0.611 ± 0.038 | 0.638 ± 0.026 | 0.672 ± 0.010 | 0.700 ± 0.008 | 0.708 ± 0.009 | 0.727 ± 0.006 | 0.732 ± 0.007 |
| Teacher scores + LR | 0.690 ± 0.035 | 0.706 ± 0.010 | 0.712 ± 0.004 | 0.713 ± 0.003 | 0.716 ± 0.000 | 0.716 ± 0.001 | 0.716 ± 0.000 | 0.716 ± 0.000 |
| TF-IDF + teacher scores + LR | 0.690 ± 0.036 | **0.714 ± 0.014** | 0.732 ± 0.012 | 0.745 ± 0.008 | 0.760 ± 0.008 | 0.769 ± 0.007 | 0.782 ± 0.005 | 0.784 ± 0.003 |
| Self-training (TF-IDF + LR) | 0.552 ± 0.026 | 0.594 ± 0.030 | 0.616 ± 0.026 | 0.656 ± 0.013 | 0.687 ± 0.016 | 0.711 ± 0.016 | 0.740 ± 0.004 | 0.746 ± 0.005 |
| *Zero-shot (no labels)* | | | | | | | | |
| Twitter-RoBERTa | **0.708 ± 0.000** | 0.708 ± 0.000 | 0.708 ± 0.000 | 0.708 | 0.708 | 0.708 | 0.708 | 0.708 |
| FinBERT | 0.668 ± 0.000 | 0.668 ± 0.000 | 0.668 ± 0.000 | 0.668 | 0.668 | 0.668 | 0.668 | 0.668 |
| VADER | 0.623 ± 0.000 | 0.623 ± 0.000 | 0.623 ± 0.000 | 0.623 | 0.623 | 0.623 | 0.623 | 0.623 |
| Teacher ensemble, PCA weights | 0.701 ± 0.000 | 0.701 ± 0.000 | 0.701 ± 0.000 | 0.701 | 0.701 | 0.701 | 0.701 | 0.701 |
| Teacher ensemble, mean | 0.702 ± 0.000 | 0.702 ± 0.000 | 0.702 ± 0.000 | 0.702 | 0.702 | 0.702 | 0.702 | 0.702 |

![Test AUC by label budget](figures/label_efficiency.png)

## Controls, ablations and re-selection

| Model | N | Test AUC |
|---|---|---|
| Two-stage, text (teacher-mean target) | 1k | 0.721 ± 0.018 |
| Two-stage, text (single-teacher target) | 1k | 0.706 ± 0.037 |
| Two-stage, text (shuffled target) | 1k | 0.714 ± 0.011 |
| Two-stage, text (DAPT) | 1k | 0.734 ± 0.013 |
| Supervised, text + metadata (no reconstruction loss) | 1k | 0.745 ± 0.017 |
| Supervised, text + metadata (no input masking) | 1k | 0.741 ± 0.012 |
| Supervised, text + metadata (masking 0.3) | 1k | 0.742 ± 0.011 |
| Supervised, text + metadata (metadata pre-training) | 1k | 0.744 ± 0.017 |
| Supervised, text (selected on large validation) | 250 | 0.663 ± 0.046 |
| Supervised, text (selected on large validation) | 1k | 0.719 ± 0.015 |
| Supervised, text (selected on large validation) | all | 0.802 ± 0.006 |
| Two-stage, text (selected on large validation) | 250 | 0.707 ± 0.038 |
| Two-stage, text (selected on large validation) | 1k | 0.724 ± 0.030 |
| Two-stage, text (selected on large validation) | all | 0.823 ± 0.003 |
| Supervised, text + metadata (selected on large validation) | 250 | 0.687 ± 0.040 |
| Supervised, text + metadata (selected on large validation) | 1k | 0.744 ± 0.011 |
| Supervised, text + metadata (selected on large validation) | all | 0.810 ± 0.007 |

## Best model and baseline per budget (chosen on in-budget validation AUC)

| Budget | Best model | Best baseline |
|---|---|---|
| 100 | Two-stage, text + metadata | TF-IDF + teacher scores + LR |
| 250 | Two-stage, text + metadata | TF-IDF + teacher scores + LR |
| 500 | Two-stage, text + metadata | TF-IDF + teacher scores + LR |
| 1k | Two-stage, text + metadata | TF-IDF + teacher scores + LR |
| 2.5k | Two-stage, text + metadata | TF-IDF + teacher scores + LR |
| 5k | Two-stage, text + metadata | TF-IDF + teacher scores + LR |
| 10k | Two-stage, text + metadata | Metadata + LightGBM |
| all | Two-stage, text + metadata | Metadata + LightGBM |

## Additional comparisons (outside the Holm correction)

| A | B | N | ΔAUC | 95 % CI |
|---|---|---|---|---|
| Two-stage, text (selected on large validation) | Supervised, text (selected on large validation) | 250 | +0.044 | [+0.013, +0.080] |
| Two-stage, text (selected on large validation) | Supervised, text (selected on large validation) | 1k | +0.005 | [-0.028, +0.041] |
| Two-stage, text (selected on large validation) | Supervised, text (selected on large validation) | all | +0.021 | [+0.007, +0.035] |
| Supervised, text + metadata (selected on large validation) | Supervised, text (selected on large validation) | 250 | +0.024 | [+0.009, +0.039] |
| Supervised, text + metadata (selected on large validation) | Supervised, text (selected on large validation) | 1k | +0.025 | [+0.012, +0.038] |
| Supervised, text + metadata (selected on large validation) | Supervised, text (selected on large validation) | all | +0.008 | [-0.010, +0.025] |
| Supervised, text + metadata (no input masking) | Supervised, text + metadata | 1k | -0.003 | [-0.010, +0.004] |
| Supervised, text + metadata (masking 0.3) | Supervised, text + metadata | 1k | -0.002 | [-0.006, +0.002] |
| Supervised, text + metadata (metadata pre-training) | Supervised, text + metadata | 1k | -0.000 | [-0.011, +0.009] |
| Two-stage, text + metadata | Supervised, text + metadata | 100 | +0.016 | [-0.011, +0.040] |
| Two-stage, text + metadata | Supervised, text + metadata | 250 | +0.048 | [+0.026, +0.072] |
| Two-stage, text + metadata | Supervised, text + metadata | 500 | +0.027 | [+0.002, +0.050] |
| Two-stage, text + metadata | Supervised, text + metadata | 1k | +0.005 | [-0.020, +0.031] |
| Two-stage, text + metadata | Supervised, text + metadata | 2.5k | +0.031 | [+0.007, +0.051] |
| Two-stage, text + metadata | Supervised, text + metadata | 5k | +0.006 | [-0.011, +0.022] |
| Two-stage, text + metadata | Supervised, text + metadata | 10k | +0.015 | [+0.000, +0.031] |
| Two-stage, text + metadata | Supervised, text + metadata | all | +0.019 | [+0.003, +0.036] |
