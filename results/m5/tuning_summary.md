Tuning on the official validation set (seed 42). Rule 4: simplest config within one seed-std of the best. Test set not used.

| model | configs_tried | search_seconds | best_config | best_valid_macro_f1 | best_seed_mean | best_seed_std | chosen_config (rule 4) | chosen_valid_macro_f1 | chosen_train_macro_f1 |
|---|---|---|---|---|---|---|---|---|---|
| Units-passed cutoff rule | 231 | 0.9 | {"a": 0.55, "b": 0.85} | 0.6029 | 0.6096 | 0.0215 | {"a": 0.55, "b": 0.85} | 0.6029 | 0.6137 |
| Softmax regression | 40 | 82.4 | {"alpha": 0.3, "lam": 0.0001, "n_iters": 5000} | 0.6625 | 0.66 | 0.0157 | {"alpha": 0.3, "lam": 0.001, "n_iters": 10000} | 0.6471 | 0.6953 |
| kNN | 56 | 8.4 | {"k": 7, "metric": "euclidean"} | 0.5537 | 0.5534 | 0.0124 | {"k": 11, "metric": "euclidean"} | 0.5519 | 0.6272 |
| Decision tree | 252 | 4.8 | {"criterion": "entropy", "max_depth": 12, "min_samples_split": 32} | 0.6344 | 0.6051 | 0.0129 | {"criterion": "entropy", "max_depth": 7, "min_samples_split": 64} | 0.6223 | 0.6721 |
| Random forest | 96 | 65.6 | {"n_estimators": 500, "max_features": null, "max_depth": null, "min_samples_leaf": 5} | 0.6523 | 0.6452 | 0.0149 | {"n_estimators": 50, "max_features": null, "max_depth": 12, "min_samples_leaf": 5} | 0.6444 | 0.8406 |
