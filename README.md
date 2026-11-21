# CSCI 3052U — Machine Learning I Group Project

## Project: Early Identification of At-Risk Students

Predicting undergraduate dropout risk (Dropout / Enrolled / Graduate) from enrollment and
early-semester academic data, using the public UCI *"Predict Students' Dropout and Academic
Success"* dataset. See `docs/Research_Proposal.pdf` for the full proposal (task, current
practice, gap, methodology, and success criteria) and `docs/Team_Contract.pdf` for the
team's working agreement.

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
tests/        sanity checks (split, leakage, normalization, gradient checks, determinism, protected splits)
notebooks/    milestone2_data_approval.ipynb, milestone3_baseline.ipynb, milestone4_models.ipynb,
              milestone5_final_experiments.ipynb
results/      M3 baseline table, tuning grid, seed runs, sklearn check, figures, experiment log
  m4/         M4 model comparison, kNN/tree grids, seed runs, imbalance, subgroups, figures
  m5/         M5 results package: main table/figure, tuning grids, seed runs, imbalance, errors,
              ablation, cohorts, subgroups, test-set results, run and experiment logs
milestone_4/  M4 progress report (.docx), slides (.pptx), speaker script, TA materials
milestone_5/  M5 draft Results section, experiment log, changes and to-do list, TA announcement
  submission/ the three Canvas files (results zip, experiment log PDF, draft Results PDF) + build script
docs/         proposal, team contract, Milestone 3 technical memo
```

## Setup

Python 3.13.15 with the pinned packages in `requirements.txt` (the same versions the
Milestone 2 notebook ran on).

```bash
# with uv
uv venv --python 3.13.15 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# or with the standard library
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Data access

`data/data.csv` is the UCI #697 file
(<https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success>,
CC BY 4.0, Realinho et al. 2021). If it's missing, `src/data.py` downloads it again. Either
way, the pipeline checks the file's SHA-256
(`3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae`) and stops if it doesn't
match.

## Reproducing Milestone 3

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

### Lab demo (2 minutes, any team member)

1. `.venv/bin/python -m tests.test_pipeline`: shows the split matches M2 and the gradient check passes.
2. `.venv/bin/python -m src.run_baselines --quick`: rebuilds the split from the raw csv and refits the
   baseline in about 4 s, printing the majority / stratified / softmax rows of the table.
3. Open `results/baseline_table.md` and `results/sklearn_check.csv` to explain the discrepancy analysis
   (memo section 4).

## Reproducing Milestone 4

```bash
.venv/bin/python -m tests.test_pipeline     # 8 checks
.venv/bin/python -m src.compare_models      # ~25 s, rewrites results/m4/
cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace milestone4_models.ipynb
```

`compare_models` reuses the M3 split, preprocessing and softmax settings (read from
`results/discrepancy.json`), tunes kNN (odd k from 1 to 55, Euclidean and cosine) and a decision tree
(the Lab 4 grid) on validation macro-F1, refits both on split seeds 0-9, and tests undersampling and
class weights for the Enrolled class. The test set is still not scored.

## Reproducing Milestone 5

```bash
.venv/bin/python -m tests.test_pipeline       # 12 checks, ~3 s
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
