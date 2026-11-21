Imbalance fixes, mean over 10 protected split seeds (validation). Each variant re-tuned on seed 42. Rule 5: keep a fix only if its mean gain beats the std of the paired gains.

| model | variant | n_train | valid_macro_f1_mean | valid_macro_f1_std | gain_vs_none_mean | gain_vs_none_std | wins_vs_none | recall_Dropout | precision_Dropout | recall_Enrolled | recall_Graduate | accuracy | chosen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Softmax regression | none | 3096 | 0.653 | 0.014 | 0.0 | - | - | 0.741 | 0.772 | 0.293 | 0.904 | 0.742 | False |
| Softmax regression | undersampled | 1668 | 0.661 | 0.018 | 0.008 | 0.013 | 7.0 | 0.67 | 0.795 | 0.575 | 0.764 | 0.7 | False |
| Softmax regression | balanced | 3096 | 0.67 | 0.015 | 0.017 | 0.014 | 8.0 | 0.68 | 0.797 | 0.573 | 0.779 | 0.71 | True |
| kNN | none | 3096 | 0.55 | 0.017 | 0.0 | - | - | 0.556 | 0.75 | 0.177 | 0.909 | 0.665 | False |
| kNN | undersampled | 1668 | 0.584 | 0.021 | 0.034 | 0.014 | 10.0 | 0.54 | 0.735 | 0.453 | 0.762 | 0.635 | True |
| Decision tree | none | 3096 | 0.585 | 0.019 | 0.0 | - | - | 0.705 | 0.735 | 0.153 | 0.917 | 0.712 | True |
| Decision tree | undersampled | 1668 | 0.609 | 0.025 | 0.025 | 0.032 | 8.0 | 0.642 | 0.785 | 0.545 | 0.675 | 0.641 | False |
| Decision tree | balanced | 3096 | 0.604 | 0.018 | 0.019 | 0.031 | 7.0 | 0.628 | 0.79 | 0.46 | 0.734 | 0.651 | False |
| Random forest | none | 3096 | 0.637 | 0.015 | 0.0 | - | - | 0.698 | 0.782 | 0.282 | 0.911 | 0.73 | False |
| Random forest | undersampled | 1668 | 0.653 | 0.017 | 0.016 | 0.025 | 9.0 | 0.613 | 0.842 | 0.616 | 0.763 | 0.689 | False |
| Random forest | balanced | 3096 | 0.664 | 0.022 | 0.027 | 0.024 | 9.0 | 0.646 | 0.826 | 0.554 | 0.805 | 0.709 | True |
