Validation, official split (seed 42) with a 2000-resample bootstrap 95% CI; mean/std over 10 protected split seeds (official test rows excluded). Test set not used. Chosen system (rule 6): Softmax regression.

| model | variant | train_macro_f1 | valid_macro_f1 | valid_macro_f1_ci_low | valid_macro_f1_ci_high | seed_mean | seed_std | valid_accuracy | precision_Dropout | recall_Dropout | recall_Enrolled | recall_Graduate | fit_seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Majority class | - | 0.222 | 0.222 | 0.211 | 0.233 | 0.222 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 1.0 | - |
| Stratified random | - | 0.329 | 0.313 | 0.279 | 0.346 | 0.338 | 0.018 | 0.373 | 0.309 | 0.319 | 0.126 | 0.497 | - |
| Units-passed cutoff rule | none | 0.614 | 0.603 | 0.564 | 0.642 | 0.61 | 0.021 | 0.664 | 0.777 | 0.507 | 0.471 | 0.834 | 0.0 |
| Softmax regression | balanced | 0.691 | 0.66 | 0.624 | 0.698 | 0.67 | 0.015 | 0.699 | 0.803 | 0.653 | 0.588 | 0.768 | 0.33 |
| kNN | undersampled | 0.605 | 0.573 | 0.534 | 0.611 | 0.584 | 0.021 | 0.633 | 0.765 | 0.488 | 0.429 | 0.798 | 0.001 |
| Decision tree | none | 0.672 | 0.622 | 0.583 | 0.662 | 0.585 | 0.019 | 0.703 | 0.691 | 0.671 | 0.328 | 0.858 | 0.014 |
| Random forest | balanced | 0.774 | 0.647 | 0.609 | 0.683 | 0.664 | 0.022 | 0.69 | 0.775 | 0.629 | 0.555 | 0.777 | 0.129 |
