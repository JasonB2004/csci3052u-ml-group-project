# AI Use Statement

Required by the project rules (sections 9–10). One entry per milestone.

## Milestone 2
- AI was used to improve some of the descriptions and summaries of the code (see the end of
  `notebooks/milestone2_data_approval.ipynb`).

## Milestone 3

| | |
|---|---|
| Tool | Claude Code (Anthropic) |
| Purpose | Drafting the `src/` modules (refactoring the M2 notebook into functions; the NumPy softmax regression), `tests/test_pipeline.py`, `notebooks/milestone3_baseline.ipynb`, the README update and the technical memo |
| Material given to the tool | Our own repository (M2 notebook, proposal, course project instructions), our lab notebooks and lecture slides for style and theory, and the public UCI dataset (CC BY 4.0, no personal identifiers). No confidential or partner data |
| Sources | The published-result comparison uses only the Realinho et al. (2022) data descriptor, which we read. No numbers from Martins et al. (2021) are reported, because we couldn't read that paper |

**How the output is verified**
- Every number in the memo, notebook and `results/` comes from running `python -m src.run_baselines`.
  Two full runs gave identical results, and `results/experiment_log.csv` records each run.
- The analytic gradient of the softmax cost is compared with finite differences (`tests/`).
- The NumPy model is compared with an independent library fit (scikit-learn `LogisticRegression`) at
  every λ in the grid (`results/sklearn_check.csv`).
- The pipeline reproduces the numbers we recorded in M2 by hand: 169 features, a 3,096 / 664 / 664
  split, and majority macro-F1 0.222.
  

## Milestone 4

| | |
|---|---|
| Tool | Claude Code (Anthropic) |
| Purpose | Drafting `src/compare_models.py`, `undersample()` and its test, `notebooks/milestone4_models.ipynb`, the progress report, the slides and the speaker script |
| Material given to the tool | Our repository and M3 results, the TA's M4 report template, example slides and talk transcript, and our lab notebooks and lecture slides for methods and style |
| Sources | Only the UCI dataset page, Realinho et al. (2022), scikit-learn (Pedregosa et al., 2011) and the course slides are cited |

**How the output is verified**
- Every number in the report, slides and script comes from `results/m4/`, written by `python -m src.compare_models`. Two runs gave identical results (apart from fit times).
- The kNN and tree searches use the Lab 3 and Lab 4 patterns, and selection is on validation only. The test set has not been scored.
- Sections 7 and 9 of the report (feedback and the peer check-in) and the blocker/next-step owners are left for the team to fill in, because they need facts only the team has.


## Milestone 5

| | |
|---|---|
| Tool | Claude Code (Anthropic) |
| Purpose | Drafting `src/final_experiments.py`, `src/test_final.py`, the M5 additions to `src/data.py` (`load_protected_splits`, feature groups, cohorts) and `src/models.py` (class weights, snapshots) with their tests, `notebooks/milestone5_final_experiments.ipynb`, the experiment log, the draft Results section and the M5 README |
| Material given to the tool | Our repository and M3/M4 results, the course project rubric and the M5 announcement, the M4 report and its mock peer review, and our lab notebooks (Labs 2-4, 6, 9) and lecture slides for methods and style |
| Sources | Methods come from the course labs and slides (random forests from Lab 9, ROC/threshold analysis from Lab 6). The parent-education codes follow the UCI #697 data dictionary. To answer when the financial and macroeconomic columns are recorded, the tool read Realinho et al. (2022, §1-§3.1, Table 1), the UCI #697 page and its API metadata, and the dataset's feature page. It matched the unemployment values against the OECD series on FRED. Members must open these sources themselves before the final report cites them |

**How the output is verified**
- The selection rules were written into `milestone_5/experiment_log.md` before the first M5 run. Every number in the draft Results section comes from a file in `results/m5/`, written by `python -m src.final_experiments` and, for the test set, `python -m src.test_final`.
- `python -m tests.test_pipeline` runs 12 checks, 4 of them new for M5:
  - protected splits never contain official test rows
  - the class-weighted gradient matches finite differences
  - the new options leave the M3 model unchanged
  - the feature groups remove exactly the intended columns
- Two full runs of `final_experiments` produced identical result files (apart from timings). The M3 and M4 commands still reproduce their logged numbers.
- The test set was scored once, after `locked_config.json` was written. `results/m5/test_log.csv` records that run.


## Milestone 6

| | |
|---|---|
| Tool | Claude Code (Anthropic) |
| Purpose | Drafting `src/m6_followup.py` (parental-education follow-up) and its test, `reproduce.sh`, the lock-time fix in `src/final_experiments.py`, the README restructure, the final report and revision response (`.docx`), the slides (`.pptx`), the speaker script, the M6 experiment log, the to-do document, and `milestone_6/build/make_docs.py`, which builds the first `.docx`/`.pptx` from `results/` |
| Material given to the tool | Our repository and M3-M5 results and write-ups, the M6 announcement, template and example slides, the TA feedback we received (M1, M2), the team contract and proposal, and our lecture slides (Weeks 2-5, Ensemble Learning) and lab notebooks (Labs 2-4, 6, 9) |
| Sources | Every method in the follow-up comes from the course: per-group confusion matrices, inspecting misclassified students' features, ROC and the fixed-TPR threshold (Lab 6), and refitting over several splits (Lab 9). The report cites only the dataset [1, 2], scikit-learn [3], the FRED unemployment table [4] and the course slides and labs [5] |

**How the output is verified**
- Every number in the report, slides and script is read from `results/m5/` or `results/m6/`. `make_docs.py` builds the tables straight from those CSVs.
- `src/m6_followup.py` stops if its per-group macro-F1 on the official validation set doesn't match `results/m5/subgroups.csv`. A 13th check in `tests/test_pipeline.py` confirms the script can't read the test set.
- A full `bash reproduce.sh` (Nov 29) reproduced every CSV in `results/m5/` exactly apart from timing columns. That run moved the lock time in `locked_config.json`, so `final_experiments` now keeps the original time when the configs are unchanged. The test set was not scored again.
