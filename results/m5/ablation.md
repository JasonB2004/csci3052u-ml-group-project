Feature-group ablation, final configs refit without re-tuning, mean over 10 protected seeds (validation). diff = setting minus all features, paired by seed.

| model | setting | n_features | valid_macro_f1_mean | valid_macro_f1_std | diff_vs_full_mean | diff_vs_full_std | wins_vs_full | recall_Dropout | precision_Dropout | recall_Enrolled |
|---|---|---|---|---|---|---|---|---|---|---|
| Softmax regression | all features (final model) | 169 | 0.67 | 0.015 | 0.0 | 0.0 | 0 | 0.68 | 0.797 | 0.573 |
| Softmax regression | enrollment-time only (no 1st-semester data) | 162 | 0.568 | 0.018 | -0.102 | 0.015 | 0 | 0.592 | 0.665 | 0.513 |
| Softmax regression | without financial (tuition, debtor, scholarship) | 166 | 0.633 | 0.017 | -0.037 | 0.01 | 0 | 0.62 | 0.745 | 0.534 |
| Softmax regression | without macro/cohort (GDP, unemployment, inflation) | 166 | 0.673 | 0.014 | 0.004 | 0.008 | 5 | 0.678 | 0.794 | 0.577 |
| Softmax regression | without demographic / family background | 69 | 0.664 | 0.014 | -0.006 | 0.013 | 1 | 0.659 | 0.809 | 0.556 |
| Softmax regression | with 2nd-semester data (after the prediction point; reference only) | 175 | 0.703 | 0.022 | 0.033 | 0.023 | 9 | 0.714 | 0.828 | 0.612 |
| Random forest | all features (final model) | 169 | 0.664 | 0.022 | 0.0 | 0.0 | 0 | 0.646 | 0.826 | 0.554 |
| Random forest | enrollment-time only (no 1st-semester data) | 162 | 0.549 | 0.018 | -0.115 | 0.028 | 0 | 0.555 | 0.658 | 0.557 |
| Random forest | without financial (tuition, debtor, scholarship) | 166 | 0.632 | 0.02 | -0.032 | 0.015 | 0 | 0.618 | 0.765 | 0.485 |
| Random forest | without macro/cohort (GDP, unemployment, inflation) | 166 | 0.662 | 0.019 | -0.002 | 0.006 | 3 | 0.648 | 0.824 | 0.55 |
| Random forest | without demographic / family background | 69 | 0.663 | 0.018 | -0.001 | 0.013 | 5 | 0.631 | 0.828 | 0.576 |
| Random forest | with 2nd-semester data (after the prediction point; reference only) | 175 | 0.702 | 0.017 | 0.038 | 0.024 | 9 | 0.697 | 0.856 | 0.606 |
