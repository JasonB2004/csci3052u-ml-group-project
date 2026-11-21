Paired comparison. Wins and mean/std of the difference over the protected split seeds; the CI is a paired bootstrap on the seed-42 validation set. The seed splits overlap (they share most training rows), so a t-test over seeds would be overconfident and isn't reported.

| model_a | model_b | a_wins | n_seeds | seed_mean_diff | seed_std_diff | valid_diff_seed42 | valid_diff_ci_low | valid_diff_ci_high |
|---|---|---|---|---|---|---|---|---|
| Units-passed cutoff rule | Softmax regression | 0 | 10 | -0.06 | 0.021 | -0.057 | -0.098 | -0.016 |
| Units-passed cutoff rule | kNN | 9 | 10 | 0.025 | 0.025 | 0.03 | -0.011 | 0.073 |
| Units-passed cutoff rule | Decision tree | 8 | 10 | 0.025 | 0.025 | -0.019 | -0.062 | 0.023 |
| Units-passed cutoff rule | Random forest | 0 | 10 | -0.055 | 0.024 | -0.044 | -0.078 | -0.006 |
| Units-passed cutoff rule | Stratified random | 10 | 10 | 0.271 | 0.02 | 0.29 | 0.239 | 0.34 |
| Softmax regression | kNN | 10 | 10 | 0.085 | 0.018 | 0.088 | 0.053 | 0.123 |
| Softmax regression | Decision tree | 10 | 10 | 0.085 | 0.014 | 0.038 | -0.002 | 0.077 |
| Softmax regression | Random forest | 8 | 10 | 0.006 | 0.021 | 0.014 | -0.018 | 0.045 |
| kNN | Decision tree | 5 | 10 | -0.0 | 0.027 | -0.05 | -0.094 | -0.007 |
| kNN | Random forest | 0 | 10 | -0.08 | 0.013 | -0.074 | -0.111 | -0.038 |
| Decision tree | Random forest | 0 | 10 | -0.08 | 0.029 | -0.024 | -0.057 | 0.011 |
