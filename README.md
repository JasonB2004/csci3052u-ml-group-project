# CSCI 3052U — Machine Learning I Group Project

## Early Identification of At-Risk Students

**Team 7 "The Null Hypothesis":** Jason Badwal, Cort Auger, Adlene Oudahmane (Saad Siddiqui was in the M1 team contract and has since left the group)

## Project Summary

We predict, at the end of a student's first semester, whether they will drop out, still be enrolled
after the normal program length, or graduate, using the public UCI *"Predict Students' Dropout and
Academic Success"* dataset (4,424 students). We compare two naive benchmarks, a units-passed cutoff
rule (a stand-in for advisors' GPA cutoffs) and four course models: softmax regression (our NumPy
code), kNN, a decision tree and a random forest. **Class-weighted softmax regression reaches
validation macro-F1 0.670 ± 0.015 over 10 protected splits** (cutoff rule 0.610, majority class
0.222; test set, scored once: 0.713 [0.675, 0.746]). The random forest ties it (0.664), and the tree
and kNN score below the cutoff rule.

## Environment Setup

Tested on Python 3.13.15 under Linux (WSL2), laptop CPU, no GPU. The packages
are pinned in `requirements.txt` (NumPy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1, matplotlib, Jupyter).

```bash
# with uv
uv venv --python 3.13.15 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# or with the standard library
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Data Setup

`data/data.csv` is the UCI #697 file
(<https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success>,
CC BY 4.0, Realinho et al. 2021). It's included in the repository. If it's missing, `src/data.py`
downloads it again. Either way, the pipeline checks the file's SHA-256
(`3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae`) and stops if it doesn't
match. No other preparation is needed: cleaning, encoding, splitting and normalization all run inside
the pipeline.

## Main Result Regeneration

```bash
bash reproduce.sh            # about 6-7 min on a laptop CPU
bash reproduce.sh --quick    # about 1 min smoke test (small grids, 3 splits; writes results/*_quick/)
```

`reproduce.sh` runs, in order:
1. `python -m tests.test_pipeline`: 13 sanity checks
2. `python -m src.final_experiments`: tuning, the 10 protected splits, imbalance, error analysis, ablations, cohorts, subgroups
3. `python -m src.m6_followup`: the parental-education follow-up
4. prints the main table

- **Fixed seeds:** official split seed 42, protected split seeds 0-9, `random_state = 42` for every model and the bootstrap.
- **Outputs:**
  - Main table (report Table 1): `results/m5/main_results.md` / `.csv`
  - Main figure (report Figure 1): `results/m5/main_results.png`
  - Follow-up (report Table 3, Figure 2): `results/m6/parent_ed_summary.md`, `results/m6/parent_ed_splits.png`
- **The test set is not scored again.** `python -m src.test_final` scored it once, on Nov 20 (`results/m5/test_log.csv`), and refuses to run a second time. Its results are in `results/m5/test_results.*`.
- **Reruns.** A rerun reproduces every CSV in `results/m5/` exactly, apart from timing columns, and adds one row to the experiment logs. `locked_config.json` keeps its original lock time.

## Expected Output

The end of `bash reproduce.sh` (some columns cut):

```
== Main table (results/m5/main_results.md)
| model                    | variant      | valid_macro_f1 | ci_low | ci_high | seed_mean | seed_std |
| Majority class           | -            | 0.222          | 0.211  | 0.233   | 0.222     | 0.0      |
| Stratified random        | -            | 0.313          | 0.279  | 0.346   | 0.338     | 0.018    |
| Units-passed cutoff rule | none         | 0.603          | 0.564  | 0.642   | 0.61      | 0.021    |
| Softmax regression       | balanced     | 0.66           | 0.624  | 0.698   | 0.67      | 0.015    |
| kNN                      | undersampled | 0.573          | 0.534  | 0.611   | 0.584     | 0.021    |
| Decision tree            | none         | 0.622          | 0.583  | 0.662   | 0.585     | 0.019    |
| Random forest            | balanced     | 0.647          | 0.609  | 0.683   | 0.664     | 0.022    |
```

and from `src.m6_followup`:

```
| model              | splits | macro_f1_he_mean | macro_f1_no_he_mean | gap_mean | gap_std | splits_with_gap_above_0 |
| Softmax regression | 10     | 0.647            | 0.667               | 0.02     | 0.062   | 7                       |
| Random forest      | 10     | 0.642            | 0.664               | 0.022    | 0.067   | 6                       |
```

## Repository layout

```
data/         raw dataset (data.csv, UCI #697, CC BY 4.0)
src/          reusable pipeline code
  data.py           load -> clean -> design matrix -> stratified split -> normalize (M2 decisions)
  models.py         softmax regression with L2 + gradient descent (NumPy, Week 5)
  evaluate.py       macro-F1, accuracy, per-class scores, confusion matrix
  run_baselines.py  regenerates every Milestone 3 result in results/
  compare_models.py tunes kNN and a decision tree and regenerates every Milestone 4 result in results/m4/
  final_experiments.py  M5: tunes every model, refits on 10 protected splits, imbalance, error analysis,
                        ablation, cohorts, subgroups; writes results/m5/ and locked_config.json
  test_final.py     M5: scores the held-out test set once with the locked configs
  m6_followup.py    M6: parental-education follow-up (Lab 6 error analysis, 10 protected splits), writes results/m6/
tests/        sanity checks (split, leakage, normalization, gradient checks, determinism, protected splits)
notebooks/    milestone2_data_approval.ipynb, milestone3_baseline.ipynb, milestone4_models.ipynb,
              milestone5_final_experiments.ipynb
results/      M3 baseline table, tuning grid, seed runs, sklearn check, figures, experiment log
  m4/         M4 model comparison, kNN/tree grids, seed runs, imbalance, subgroups, figures
  m5/         M5 results package: main table/figure, tuning grids, seed runs, imbalance, errors,
              ablation, cohorts, subgroups, test-set results, run and experiment logs
  m6/         M6 parental-education follow-up: per-group confusion, missed Dropouts, ROC, 10-split gap
milestone_4/  M4 progress report (.docx), slides (.pptx), speaker script, TA materials
milestone_5/  M5 draft Results section, experiment log, changes and to-do list, TA announcement
  submission/ the three Canvas files (results zip, experiment log PDF, draft Results PDF) + build script
milestone_6/  M6 final report (.docx), revision response, slides (.pptx), speaker script, experiment log, to-do
docs/         proposal, team contract, Milestone 3 technical memo
reproduce.sh  one command that regenerates the main results (see below)
```

## Milestone history

How each earlier milestone's results are reproduced. `reproduce.sh` covers M5 and M6.

### Reproducing Milestone 3

Run from the repository root, in this order:

```bash
.venv/bin/python -m tests.test_pipeline     # 7 checks, ~15 s
.venv/bin/python -m src.run_baselines       # full run, ~3 min, rewrites results/
```

Then open `notebooks/milestone3_baseline.ipynb` for the walkthrough (it reads `results/`, so
run the script first), or re-execute it:

```bash
cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace milestone3_baseline.ipynb
```

Fixed settings: split seed 42 (official) plus seeds 0–9 for variability, stratified 70/15/15,
softmax regression α = 0.3, λ = 0, 5,000 GD iterations (chosen on validation macro-F1 from the
grid in `results/tuning_grid.csv`). The test set is not scored anywhere in Milestone 3.

#### Lab demo (2 minutes, any team member)

1. `.venv/bin/python -m tests.test_pipeline`: shows the split matches M2 and the gradient check passes.
2. `.venv/bin/python -m src.run_baselines --quick`: rebuilds the split from the raw csv and refits the
   baseline in about 4 s, printing the majority / stratified / softmax rows of the table.
3. Open `results/baseline_table.md` and `results/sklearn_check.csv` to explain the discrepancy analysis
   (memo section 4).

### Reproducing Milestone 4

```bash
.venv/bin/python -m tests.test_pipeline     # 8 checks
.venv/bin/python -m src.compare_models      # ~25 s, rewrites results/m4/
cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace milestone4_models.ipynb
```

`compare_models` reuses the M3 split, preprocessing and softmax settings (read from
`results/discrepancy.json`), tunes kNN (odd k from 1 to 55, Euclidean and cosine) and a decision tree
(the Lab 4 grid) on validation macro-F1, refits both on split seeds 0-9, and tests undersampling and
class weights for the Enrolled class. The test set is still not scored.

### Reproducing Milestone 5

```bash
.venv/bin/python -m tests.test_pipeline       # 12 checks in M5 (13 since M6), ~3 s
.venv/bin/python -m src.final_experiments     # ~6 min, rewrites results/m5/ (test set not scored)
.venv/bin/python -m src.test_final            # scores the test set ONCE; refuses to run a second time
cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace milestone5_final_experiments.ipynb
```

`python -m src.final_experiments --quick` is a 1-minute smoke test that writes to `results/m5_quick/` (not tracked).

The selection rules were written into `milestone_5/experiment_log.md` before the first run:
- **Tuning:** every model is tuned on the official seed-42 validation set.
- **Simplest within noise:** in each family, the simplest config within one seed-std of the best is kept.
- **Imbalance fixes:** a fix is kept only if its gain over 10 splits beats the spread of that gain.
- **Protected splits:** every final config is refit on 10 protected splits. `load_protected_splits` keeps the official test students out of every train/validation set; the M4 seed runs didn't.
- **Test set:** only `src/test_final.py` scores it, after `results/m5/locked_config.json` is written.

## Milestones

| # | Milestone | Due |
|---|---|---|
| 1 | Proposal & Team Contract | Sept 18, 2026 |
| 2 | Dataset & Problem Approval | Oct 2, 2026 |
| 3 | Baseline Reproduction | Oct 19, 2026 |
| 4 | Progress Presentation | Oct 30, 2026 |
| 5 | Final Experiments & Analysis | Nov 20, 2026 |
| 6 | Final Report, Repository & Demo | Dec 4, 2026 |
| 7 | Individual Reflection & Oral Defence | Dec 7, 2026 |

## Status

Milestone 6 (final report, repository and demo): `reproduce.sh` regenerates the main results in one
command, and `src/m6_followup.py` follows up the M5 parental-education gap. Over 10 protected splits the gap
is 0.020 ± 0.062 rather than the 0.134 seen on one split, so it was mostly small-group noise. The report,
slides, speaker script and revision response are in `milestone_6/`.

Milestone 5 (final experiments and analysis):
- **Main result.** Class-weighted softmax regression is the chosen model, with validation macro-F1 0.670 ± 0.015 over 10 protected splits.
- **New random forest.** Bagged trees (Lab 9) are tied with softmax at 0.664.
- **New benchmark.** A two-threshold rule on first-semester units passed scores 0.610, and both the decision tree (0.585) and kNN (0.584) score below it.
- **Test set, scored once.** Softmax 0.713 [0.675, 0.746]: same ranking as validation, but optimistic.
- **Analysis.** Imbalance fixes over 10 splits, error analysis, feature-group ablation, leave-one-cohort-out and subgroups with bootstrap CIs.
- **Where to find it.** The draft Results section, experiment log and to-do list are in `milestone_5/`.

Milestone 4 (progress presentation): kNN (k = 7) and a decision tree (entropy, depth 12) compared
with the M3 baseline on the same protocol. Softmax regression is still best (validation macro-F1
0.667 ± 0.020 over 10 seeds, against 0.624 for the tree and 0.564 for kNN). Report, slides and
script are in `milestone_4/`.

Milestone 3 (baseline reproduction): pipeline in `src/`, naive benchmarks and a softmax-regression
baseline, baseline table and discrepancy analysis in `results/` and
`docs/Baseline Reproduction Technical Memo.pdf`. Validation macro-F1 is 0.661 (0.667 ± 0.020 over 10 split
seeds), against 0.222 for the majority class and the pre-registered success bar of 0.272.
