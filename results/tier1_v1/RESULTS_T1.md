# Tier-1 results

Split: pseudo_user (salt `finsent-user-t1`); posts {'train': 70692, 'val': 14709, 'test': 21063}; labeled {'train': 12155, 'val': 2393, 'test': 4006}. Author clusters: 6547. AUC is the mean over seeds of single-run test AUC; intervals: two-level bootstrap over authors and seeds.

## Confirmatory comparisons (Holm over 16 tests, δ = 0.01)

| # | Claim | A | B | N | ΔAUC | 95 % CI | 90 % CI | p (Holm) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | H1 | twostage_text | sup_text | 250 | +0.0822 | [+0.0600, +0.1052] | [+0.0636, +0.1015] | 0.000 | supported |
| 2 | H1 | twostage_text | sup_text | 1000 | +0.0025 | [-0.0208, +0.0251] | [-0.0173, +0.0213] | 1.000 | inconclusive |
| 3 | H1 | twostage_text | sup_text | all | +0.0181 | [+0.0036, +0.0320] | [+0.0060, +0.0297] | 0.228 | inconclusive |
| 4 | H2 | twostage_text | twostage_text@shuffled | 1000 | +0.0072 | [-0.0159, +0.0306] | [-0.0123, +0.0271] | 1.000 | inconclusive |
| 5 | H2 | twostage_text | twostage_text@dapt | 1000 | -0.0126 | [-0.0302, +0.0033] | [-0.0273, +0.0004] | 1.000 | inconclusive |
| 6 | H3 | twostage_text | twostage_text@mean | 1000 | +0.0003 | [-0.0137, +0.0134] | [-0.0113, +0.0113] | 1.000 | inconclusive |
| 7 | H3 | twostage_text | twostage_text@single | 1000 | +0.0156 | [-0.0033, +0.0351] | [-0.0009, +0.0316] | 1.000 | inconclusive |
| 8 | H4 | sup_multimodal | sup_text | 250 | +0.0412 | [+0.0147, +0.0678] | [+0.0189, +0.0619] | 0.039 | supported |
| 9 | H4 | sup_multimodal | sup_text | 1000 | +0.0249 | [+0.0119, +0.0375] | [+0.0136, +0.0352] | 0.014 | supported |
| 10 | H4 | sup_multimodal | sup_text | all | +0.0057 | [-0.0134, +0.0243] | [-0.0106, +0.0209] | 1.000 | inconclusive |
| 11 | H5 | sup_multimodal | sup_multimodal@alpha0 | 1000 | -0.0008 | [-0.0121, +0.0104] | [-0.0101, +0.0084] | 1.000 | inconclusive |
| 12 | H5 | sup_multimodal_ss | sup_multimodal | 250 | +0.0149 | [-0.0038, +0.0327] | [-0.0011, +0.0297] | 1.000 | inconclusive |
| 13 | H5 | sup_multimodal_ss | sup_multimodal | 1000 | -0.0003 | [-0.0120, +0.0122] | [-0.0099, +0.0099] | 1.000 | not supported (equivalent) |
| 14 | H6 | best_system (twostage_multimodal) | best_baseline (tfidf_teacher_lr) | 250 | -0.0064 | [-0.0365, +0.0218] | [-0.0313, +0.0176] | 1.000 | inconclusive |
| 15 | H6 | best_system (twostage_multimodal) | best_baseline (tfidf_teacher_lr) | 1000 | +0.0038 | [-0.0264, +0.0295] | [-0.0209, +0.0260] | 1.000 | inconclusive |
| 16 | H6 | best_system (twostage_multimodal) | best_baseline (meta_lgbm) | all | +0.2019 | [+0.1506, +0.2514] | [+0.1591, +0.2437] | 0.000 | supported |

## Test AUC by label budget

| System | 100 | 250 | 500 | 1000 | 2500 | 5000 | 10000 | all |
|---|---|---|---|---|---|---|---|---|
| sup_text | 0.624 | 0.618 | 0.694 | 0.719 | 0.750 | 0.772 | 0.794 | 0.805 |
| sup_multimodal | 0.643 | 0.659 | 0.714 | 0.744 | 0.769 | 0.792 | 0.810 | 0.810 |
| sup_multimodal_ss | 0.626 | 0.674 | 0.716 | 0.743 | 0.777 | 0.785 | 0.807 | 0.812 |
| twostage_text | 0.641 | 0.700 | 0.701 | 0.721 | 0.773 | 0.792 | 0.812 | 0.823 |
| twostage_multimodal | 0.659 | 0.707 | 0.741 | 0.749 | 0.800 | 0.798 | 0.825 | 0.830 |
| teacher_roberta | 0.708 | 0.708 | 0.708 | 0.708 | 0.708 | 0.708 | 0.708 | 0.708 |
| teacher_finbert | 0.668 | 0.668 | 0.668 | 0.668 | 0.668 | 0.668 | 0.668 | 0.668 |
| teacher_vader | 0.623 | 0.623 | 0.623 | 0.623 | 0.623 | 0.623 | 0.623 | 0.623 |
| ensemble_pca | 0.701 | 0.701 | 0.701 | 0.701 | 0.701 | 0.701 | 0.701 | 0.701 |
| ensemble_mean | 0.702 | 0.702 | 0.702 | 0.702 | 0.702 | 0.702 | 0.702 | 0.702 |
| tfidf_lr | 0.552 | 0.594 | 0.616 | 0.655 | 0.686 | 0.711 | 0.739 | 0.745 |
| nbsvm | 0.529 | 0.556 | 0.577 | 0.605 | 0.647 | 0.675 | 0.720 | 0.732 |
| linear_svm | 0.551 | 0.592 | 0.612 | 0.652 | 0.683 | 0.707 | 0.735 | 0.744 |
| meta_lr | 0.549 | 0.599 | 0.628 | 0.649 | 0.671 | 0.663 | 0.650 | 0.651 |
| meta_lgbm | 0.551 | 0.579 | 0.582 | 0.595 | 0.620 | 0.626 | 0.625 | 0.628 |
| tfidf_meta_lr | 0.553 | 0.611 | 0.638 | 0.672 | 0.700 | 0.708 | 0.727 | 0.732 |
| teacher_lr | 0.690 | 0.706 | 0.712 | 0.713 | 0.716 | 0.716 | 0.716 | 0.716 |
| tfidf_teacher_lr | 0.690 | 0.714 | 0.732 | 0.745 | 0.760 | 0.769 | 0.782 | 0.784 |
| self_training | 0.552 | 0.594 | 0.616 | 0.656 | 0.687 | 0.711 | 0.740 | 0.746 |
| twostage_text@mean |  |  |  | 0.721 |  |  |  |  |
| twostage_text@single |  |  |  | 0.706 |  |  |  |  |
| twostage_text@shuffled |  |  |  | 0.714 |  |  |  |  |
| twostage_text@dapt |  |  |  | 0.734 |  |  |  |  |
| sup_multimodal@alpha0 |  |  |  | 0.745 |  |  |  |  |
| sup_multimodal@mask0 |  |  |  | 0.741 |  |  |  |  |
| sup_multimodal@mask0.3 |  |  |  | 0.742 |  |  |  |  |
| sup_multimodal@pretrain5 |  |  |  | 0.744 |  |  |  |  |
| sup_text@oracle |  | 0.663 |  | 0.719 |  |  |  | 0.802 |
| twostage_text@oracle |  | 0.707 |  | 0.724 |  |  |  | 0.823 |
| sup_multimodal@oracle |  | 0.687 |  | 0.744 |  |  |  | 0.810 |

![budget curves](figures/budget_curves.png)

## Best system / baseline per budget (chosen on in-budget validation AUC)

| Budget | Best system | Best baseline |
|---|---|---|
| 100 | twostage_multimodal | tfidf_teacher_lr |
| 250 | twostage_multimodal | tfidf_teacher_lr |
| 500 | twostage_multimodal | tfidf_teacher_lr |
| 1000 | twostage_multimodal | tfidf_teacher_lr |
| 2500 | twostage_multimodal | tfidf_teacher_lr |
| 5000 | twostage_multimodal | tfidf_teacher_lr |
| 10000 | twostage_multimodal | meta_lgbm |
| all | twostage_multimodal | meta_lgbm |

## Sensitivity (not part of the confirmatory family)

| A | B | N | ΔAUC | 95 % CI |
|---|---|---|---|---|
| twostage_text@oracle | sup_text@oracle | 250 | +0.0438 | [+0.0134, +0.0797] |
| twostage_text@oracle | sup_text@oracle | 1000 | +0.0048 | [-0.0277, +0.0409] |
| twostage_text@oracle | sup_text@oracle | all | +0.0210 | [+0.0072, +0.0346] |
| sup_multimodal@oracle | sup_text@oracle | 250 | +0.0239 | [+0.0087, +0.0392] |
| sup_multimodal@oracle | sup_text@oracle | 1000 | +0.0249 | [+0.0117, +0.0378] |
| sup_multimodal@oracle | sup_text@oracle | all | +0.0084 | [-0.0096, +0.0250] |
| sup_multimodal@mask0 | sup_multimodal | 1000 | -0.0029 | [-0.0098, +0.0040] |
| sup_multimodal@mask0.3 | sup_multimodal | 1000 | -0.0021 | [-0.0059, +0.0019] |
| sup_multimodal@pretrain5 | sup_multimodal | 1000 | -0.0000 | [-0.0108, +0.0095] |
| twostage_multimodal | sup_multimodal | 100 | +0.0159 | [-0.0107, +0.0402] |
| twostage_multimodal | sup_multimodal | 250 | +0.0485 | [+0.0258, +0.0724] |
| twostage_multimodal | sup_multimodal | 500 | +0.0271 | [+0.0024, +0.0502] |
| twostage_multimodal | sup_multimodal | 1000 | +0.0053 | [-0.0205, +0.0312] |
| twostage_multimodal | sup_multimodal | 2500 | +0.0305 | [+0.0072, +0.0507] |
| twostage_multimodal | sup_multimodal | 5000 | +0.0057 | [-0.0105, +0.0217] |
| twostage_multimodal | sup_multimodal | 10000 | +0.0153 | [+0.0003, +0.0311] |
| twostage_multimodal | sup_multimodal | all | +0.0193 | [+0.0029, +0.0358] |
