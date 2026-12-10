# Tier-1 results

Split: pseudo_user (salt `finsent-user-t1v2`); posts {'train': 73089, 'val': 12466, 'test': 20909}; labeled {'train': 12533, 'val': 1997, 'test': 4024}. Author clusters: 6547. AUC is the mean over seeds of single-run test AUC; intervals: two-level bootstrap over authors and seeds.

## Confirmatory comparisons (Holm over 16 tests, δ = 0.01)

| # | Claim | A | B | N | ΔAUC | 95 % CI | 90 % CI | p (Holm) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | H1 | twostage_text | sup_text | 250 | +0.0171 | [-0.0156, +0.0441] | [-0.0095, +0.0407] | 1.000 | inconclusive |
| 2 | H1 | twostage_text | sup_text | 1000 | +0.0261 | [-0.0012, +0.0522] | [+0.0032, +0.0472] | 0.767 | inconclusive |
| 3 | H1 | twostage_text | sup_text | all | +0.0111 | [-0.0061, +0.0289] | [-0.0036, +0.0252] | 1.000 | inconclusive |
| 4 | H2 | twostage_text | twostage_text@shuffled | 1000 | +0.0068 | [-0.0157, +0.0318] | [-0.0119, +0.0279] | 1.000 | inconclusive |
| 5 | H2 | twostage_text | twostage_text@dapt | 1000 | +0.0054 | [-0.0159, +0.0283] | [-0.0130, +0.0246] | 1.000 | inconclusive |
| 6 | H3 | twostage_text | twostage_text@mean | 1000 | -0.0037 | [-0.0187, +0.0113] | [-0.0157, +0.0089] | 1.000 | inconclusive |
| 7 | H3 | twostage_text | twostage_text@single | 1000 | -0.0081 | [-0.0220, +0.0054] | [-0.0199, +0.0030] | 1.000 | inconclusive |
| 8 | H4 | sup_multimodal | sup_text | 250 | +0.0182 | [-0.0131, +0.0524] | [-0.0084, +0.0461] | 1.000 | inconclusive |
| 9 | H4 | sup_multimodal | sup_text | 1000 | +0.0513 | [+0.0222, +0.0833] | [+0.0267, +0.0767] | 0.016 | supported |
| 10 | H4 | sup_multimodal | sup_text | all | +0.0031 | [-0.0160, +0.0234] | [-0.0124, +0.0203] | 1.000 | inconclusive |
| 11 | H5 | sup_multimodal | sup_multimodal@alpha0 | 1000 | +0.0029 | [-0.0086, +0.0157] | [-0.0070, +0.0135] | 1.000 | inconclusive |
| 12 | H5 | sup_multimodal_ss | sup_multimodal | 250 | +0.0128 | [-0.0053, +0.0314] | [-0.0025, +0.0282] | 1.000 | inconclusive |
| 13 | H5 | sup_multimodal_ss | sup_multimodal | 1000 | +0.0020 | [-0.0143, +0.0184] | [-0.0118, +0.0158] | 1.000 | inconclusive |
| 14 | H6 | best_system (twostage_multimodal) | best_baseline (tfidf_teacher_lr) | 250 | +0.0285 | [-0.0056, +0.0595] | [-0.0001, +0.0548] | 1.000 | inconclusive |
| 15 | H6 | best_system (twostage_multimodal) | best_baseline (tfidf_teacher_lr) | 1000 | +0.0329 | [+0.0051, +0.0585] | [+0.0091, +0.0547] | 0.280 | inconclusive |
| 16 | H6 | best_system (twostage_multimodal) | best_baseline (tfidf_teacher_lr) | all | +0.0505 | [+0.0163, +0.0828] | [+0.0214, +0.0777] | 0.045 | supported |

## Test AUC by label budget

| System | 100 | 250 | 500 | 1000 | 2500 | 5000 | 10000 | all |
|---|---|---|---|---|---|---|---|---|
| sup_text | 0.601 | 0.644 | 0.653 | 0.672 | 0.696 | 0.734 | 0.762 | 0.791 |
| sup_multimodal | 0.637 | 0.663 | 0.702 | 0.723 | 0.745 | 0.766 | 0.783 | 0.794 |
| sup_multimodal_ss | 0.642 | 0.675 | 0.684 | 0.725 | 0.737 | 0.763 | 0.782 | 0.799 |
| twostage_text | 0.638 | 0.661 | 0.675 | 0.698 | 0.739 | 0.770 | 0.790 | 0.802 |
| twostage_multimodal | 0.670 | 0.710 | 0.722 | 0.751 | 0.779 | 0.788 | 0.812 | 0.826 |
| teacher_roberta | 0.680 | 0.680 | 0.680 | 0.680 | 0.680 | 0.680 | 0.680 | 0.680 |
| teacher_finbert | 0.638 | 0.638 | 0.638 | 0.638 | 0.638 | 0.638 | 0.638 | 0.638 |
| teacher_vader | 0.545 | 0.545 | 0.545 | 0.545 | 0.545 | 0.545 | 0.545 | 0.545 |
| ensemble_pca | 0.654 | 0.654 | 0.654 | 0.654 | 0.654 | 0.654 | 0.654 | 0.654 |
| ensemble_mean | 0.652 | 0.652 | 0.652 | 0.652 | 0.652 | 0.652 | 0.652 | 0.652 |
| tfidf_lr | 0.543 | 0.573 | 0.606 | 0.640 | 0.684 | 0.713 | 0.731 | 0.743 |
| nbsvm | 0.499 | 0.527 | 0.534 | 0.554 | 0.600 | 0.636 | 0.675 | 0.690 |
| linear_svm | 0.541 | 0.574 | 0.605 | 0.639 | 0.686 | 0.711 | 0.730 | 0.740 |
| meta_lr | 0.569 | 0.592 | 0.622 | 0.639 | 0.668 | 0.677 | 0.680 | 0.684 |
| meta_lgbm | 0.534 | 0.544 | 0.569 | 0.580 | 0.614 | 0.630 | 0.646 | 0.663 |
| tfidf_meta_lr | 0.572 | 0.599 | 0.632 | 0.666 | 0.697 | 0.718 | 0.732 | 0.742 |
| teacher_lr | 0.658 | 0.673 | 0.675 | 0.682 | 0.682 | 0.683 | 0.684 | 0.685 |
| tfidf_teacher_lr | 0.660 | 0.681 | 0.688 | 0.718 | 0.740 | 0.756 | 0.768 | 0.776 |
| self_training | 0.542 | 0.571 | 0.603 | 0.640 | 0.683 | 0.713 | 0.731 | 0.743 |
| twostage_text@mean |  | 0.658 |  | 0.701 |  |  |  |  |
| twostage_text@single |  | 0.671 |  | 0.706 |  |  |  |  |
| twostage_text@shuffled |  | 0.638 |  | 0.691 |  |  |  |  |
| twostage_text@dapt |  | 0.653 |  | 0.692 |  |  |  |  |
| sup_multimodal@alpha0 |  |  |  | 0.720 |  |  |  |  |
| sup_multimodal@mask0 |  |  |  | 0.728 |  |  |  |  |
| sup_multimodal@mask0.3 |  |  |  | 0.725 |  |  |  |  |
| sup_multimodal@pretrain5 |  |  |  | 0.727 |  |  |  |  |
| sup_text@oracle |  | 0.628 |  | 0.672 |  |  |  | 0.788 |
| twostage_text@oracle |  | 0.686 |  | 0.710 |  |  |  | 0.799 |
| sup_multimodal@oracle |  | 0.687 |  | 0.724 |  |  |  | 0.787 |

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
| 10000 | twostage_multimodal | tfidf_teacher_lr |
| all | twostage_multimodal | tfidf_teacher_lr |

## Sensitivity (not part of the confirmatory family)

| A | B | N | ΔAUC | 95 % CI |
|---|---|---|---|---|
| twostage_text@oracle | sup_text@oracle | 250 | +0.0583 | [+0.0279, +0.0879] |
| twostage_text@oracle | sup_text@oracle | 1000 | +0.0384 | [+0.0070, +0.0678] |
| twostage_text@oracle | sup_text@oracle | all | +0.0102 | [-0.0094, +0.0321] |
| sup_multimodal@oracle | sup_text@oracle | 250 | +0.0597 | [+0.0391, +0.0817] |
| sup_multimodal@oracle | sup_text@oracle | 1000 | +0.0527 | [+0.0263, +0.0814] |
| sup_multimodal@oracle | sup_text@oracle | all | -0.0011 | [-0.0267, +0.0250] |
| sup_multimodal@mask0 | sup_multimodal | 1000 | +0.0051 | [-0.0095, +0.0187] |
| sup_multimodal@mask0.3 | sup_multimodal | 1000 | +0.0017 | [-0.0068, +0.0111] |
| sup_multimodal@pretrain5 | sup_multimodal | 1000 | +0.0042 | [-0.0156, +0.0205] |
| twostage_multimodal | sup_multimodal | 100 | +0.0326 | [+0.0016, +0.0612] |
| twostage_multimodal | sup_multimodal | 250 | +0.0473 | [+0.0159, +0.0747] |
| twostage_multimodal | sup_multimodal | 500 | +0.0206 | [+0.0011, +0.0401] |
| twostage_multimodal | sup_multimodal | 1000 | +0.0281 | [+0.0053, +0.0496] |
| twostage_multimodal | sup_multimodal | 2500 | +0.0332 | [+0.0097, +0.0529] |
| twostage_multimodal | sup_multimodal | 5000 | +0.0226 | [+0.0093, +0.0339] |
| twostage_multimodal | sup_multimodal | 10000 | +0.0289 | [+0.0128, +0.0450] |
| twostage_multimodal | sup_multimodal | all | +0.0323 | [+0.0172, +0.0472] |
| twostage_text | twostage_text@shuffled | 250 | +0.0236 | [-0.0082, +0.0521] |
| twostage_text | twostage_text@dapt | 250 | +0.0083 | [-0.0164, +0.0339] |
| twostage_text | twostage_text@mean | 250 | +0.0035 | [-0.0065, +0.0136] |
| twostage_text | twostage_text@single | 250 | -0.0091 | [-0.0240, +0.0051] |
