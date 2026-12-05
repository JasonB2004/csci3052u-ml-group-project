# Parental-education follow-up (M6)

Written by `python -m src.m6_followup`. Validation data only; the test set is not read.

## Official validation set, per-group scores

| model | group | n | n_Dropout | macro_f1 | macro_f1_ci_low | macro_f1_ci_high | recall_Dropout | precision_Dropout | recall_Enrolled | recall_Graduate |
|---|---|---|---|---|---|---|---|---|---|---|
| Softmax regression | higher education | 99 | 33 | 0.545 | 0.448 | 0.635 | 0.545 | 0.783 | 0.545 | 0.545 |
| Softmax regression | no higher education | 551 | 170 | 0.68 | 0.639 | 0.719 | 0.659 | 0.806 | 0.604 | 0.804 |
| Random forest | higher education | 99 | 33 | 0.526 | 0.427 | 0.618 | 0.515 | 0.708 | 0.364 | 0.682 |
| Random forest | no higher education | 551 | 170 | 0.668 | 0.626 | 0.708 | 0.647 | 0.775 | 0.594 | 0.793 |

## Missed vs caught Dropouts (softmax)

| group | true_Dropouts | n | predicted_Enrolled | predicted_Graduate | passed_share_1st_sem | Curricular units 1st sem (grade) | Tuition fees up to date |
|---|---|---|---|---|---|---|---|
| higher education | caught | 18 | 0 | 0 | 0.108 | 2.75 | 0.833 |
| higher education | missed | 15 | 12 | 3 | 0.671 | 12.831 | 1.0 |
| no higher education | caught | 112 | 0 | 0 | 0.3 | 5.364 | 0.5 |
| no higher education | missed | 58 | 32 | 26 | 0.773 | 11.859 | 0.948 |

## ROC and the Lab 6 threshold for 80% Dropout recall (softmax)

| group | n | n_Dropout | auc_Dropout | threshold_for_80pct_recall | tpr_at_threshold | fpr_at_threshold |
|---|---|---|---|---|---|---|
| higher education | 99 | 33 | 0.847 | 0.253 | 0.788 | 0.182 |
| no higher education | 551 | 170 | 0.882 | 0.284 | 0.806 | 0.155 |

## The gap on 10 protected splits

| model | splits | macro_f1_he_mean | macro_f1_he_std | macro_f1_no_he_mean | macro_f1_no_he_std | gap_mean | gap_std | splits_with_gap_above_0 | gap_recall_Dropout_mean | gap_recall_Dropout_std | n_he_mean | n_Dropout_he_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Softmax regression | 10 | 0.647 | 0.06 | 0.667 | 0.014 | 0.02 | 0.062 | 7 | 0.03 | 0.105 | 88.9 | 27.7 |
| Random forest | 10 | 0.642 | 0.054 | 0.664 | 0.027 | 0.022 | 0.067 | 6 | 0.098 | 0.101 | 88.9 | 27.7 |

## Group profile by true class (3,760 development students)

| group | true_class | n | share_of_group | passed_share_1st_sem | Curricular units 1st sem (grade) | Tuition fees up to date | Scholarship holder |
|---|---|---|---|---|---|---|---|
| higher education | Dropout | 167 | 0.316 | 0.431 | 7.409 | 0.754 | 0.042 |
| higher education | Enrolled | 124 | 0.234 | 0.728 | 11.11 | 0.935 | 0.048 |
| higher education | Graduate | 238 | 0.45 | 0.944 | 12.702 | 0.983 | 0.122 |
| no higher education | Dropout | 963 | 0.308 | 0.417 | 7.281 | 0.666 | 0.114 |
| no higher education | Enrolled | 548 | 0.175 | 0.712 | 11.087 | 0.947 | 0.179 |
| no higher education | Graduate | 1612 | 0.516 | 0.934 | 12.632 | 0.988 | 0.419 |
