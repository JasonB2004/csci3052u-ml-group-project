One-time test-set evaluation (664 students), 2026-11-20, configs locked 2026-11-20T15:24:18. 2000-resample bootstrap 95% CI. Chosen system: Softmax regression. valid = the same fits on the official validation set.

| model | variant | valid_macro_f1 | test_macro_f1 | test_macro_f1_ci_low | test_macro_f1_ci_high | test_accuracy | test_precision_Dropout | test_recall_Dropout | test_recall_Enrolled | test_recall_Graduate |
|---|---|---|---|---|---|---|---|---|---|---|
| Majority class | - | 0.222 | 0.222 | 0.209 | 0.233 | 0.498 | 0.0 | 0.0 | 0.0 | 1.0 |
| Stratified random | - | 0.313 | 0.335 | 0.299 | 0.372 | 0.384 | 0.318 | 0.327 | 0.185 | 0.492 |
| Units-passed cutoff rule | none | 0.603 | 0.64 | 0.601 | 0.676 | 0.697 | 0.823 | 0.607 | 0.479 | 0.834 |
| Softmax regression | balanced | 0.66 | 0.713 | 0.675 | 0.746 | 0.745 | 0.838 | 0.724 | 0.672 | 0.785 |
| kNN | undersampled | 0.573 | 0.6 | 0.563 | 0.637 | 0.652 | 0.788 | 0.556 | 0.462 | 0.782 |
| Decision tree | none | 0.622 | 0.618 | 0.58 | 0.655 | 0.709 | 0.743 | 0.729 | 0.269 | 0.855 |
| Random forest | balanced | 0.647 | 0.706 | 0.67 | 0.74 | 0.742 | 0.842 | 0.696 | 0.655 | 0.804 |
