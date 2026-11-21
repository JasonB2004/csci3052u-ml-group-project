"""
Milestone 5: score the held-out test set ONCE, with the configuration locked by
src/final_experiments.py.

    python -m src.final_experiments   # first: tune, compare, write results/m5/locked_config.json
    python -m src.test_final          # then: the one and only test-set evaluation

The test set has been held out since M2 (Week 3 p.51-52: it estimates performance on new
students, so it can't be used to choose anything). This script:
  - refuses to run without results/m5/locked_config.json
  - refuses to run a second time once results/m5/test_results.csv exists, unless you pass
    --i-know-this-reuses-the-test-set (any rerun must then be reported as such)
  - fits exactly the locked configs on the official training split (the same fits that were
    scored on validation), predicts the 664 test students and writes results/m5/test_*.
Nothing in the project may be changed because of these numbers.
"""
import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data import CLASS_ORDER, RANDOM_STATE, load_protected_splits
from src.evaluate import evaluate, plot_confusion
from src.final_experiments import (NAMES, RESULTS_DIR, bootstrap_ci, fit_model, macro_f1_fast, md_table, part,
                                   precision_dropout, recall_dropout, subgroup_attributes)

M5_DIR = RESULTS_DIR / "m5"
RERUN_FLAG = "--i-know-this-reuses-the-test-set"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(RERUN_FLAG, dest="rerun", action="store_true",
                        help="score the test set again even though it has already been used")
    args = parser.parse_args()
    start = time.perf_counter()

    locked_path = M5_DIR / "locked_config.json"
    if not locked_path.exists():
        sys.exit("results/m5/locked_config.json is missing. Run python -m src.final_experiments first.")
    if (M5_DIR / "test_results.csv").exists() and not args.rerun:
        sys.exit("The test set has already been scored (results/m5/test_results.csv exists). "
                 f"It is meant to be used once. Pass {RERUN_FLAG} only if you must, and report it.")
    with open(locked_path) as f:
        locked = json.load(f)
    if locked.get("quick"):
        sys.exit("locked_config.json comes from a --quick run. Run the full python -m src.final_experiments first.")

    s = load_protected_splits(RANDOM_STATE)
    t_te = s["t_test"].to_numpy()
    t_va = s["t_valid"].to_numpy()
    chosen = locked["chosen_system"]
    print(f"Scoring the official test set ({len(t_te)} students) once. Locked {locked['written']}, "
          f"chosen system: {NAMES[chosen]}")

    preds_te, preds_va, probas_te = {}, {}, {}
    for name, strategy in [("majority", "most_frequent"), ("stratified", "stratified")]:
        dummy = DummyClassifier(strategy=strategy, random_state=RANDOM_STATE).fit(s["X_train"], s["t_train"])
        preds_te[name], preds_va[name] = dummy.predict(s["X_test"]), dummy.predict(s["X_valid"])
    for family, spec in locked["final_models"].items():
        X_tr, t_tr = part(s, family, "train")
        model, _, _ = fit_model(family, spec["config"], spec["variant"], X_tr, t_tr, RANDOM_STATE)
        preds_te[family] = np.asarray(model.predict(part(s, family, "test")[0]))
        preds_va[family] = np.asarray(model.predict(part(s, family, "valid")[0]))
        if hasattr(model, "predict_proba"):
            probas_te[family] = np.asarray(model.predict_proba(part(s, family, "test")[0]))

    order = ["majority", "stratified"] + list(locked["final_models"])
    rows = []
    for name in order:
        te = evaluate(t_te, preds_te[name])
        lo, hi = bootstrap_ci(t_te, preds_te[name])
        rlo, rhi = bootstrap_ci(t_te, preds_te[name], stat=recall_dropout)
        plo, phi = bootstrap_ci(t_te, preds_te[name], stat=precision_dropout)
        r = {"model": NAMES[name], "variant": locked["final_models"].get(name, {}).get("variant", "-"),
             "valid_macro_f1": macro_f1_fast(t_va, preds_va[name]),
             "test_macro_f1": te["macro_f1"], "test_macro_f1_ci_low": lo, "test_macro_f1_ci_high": hi,
             "test_accuracy": te["accuracy"],
             "test_precision_Dropout": te["precision_Dropout"], "precision_Dropout_ci_low": plo,
             "precision_Dropout_ci_high": phi,
             "test_recall_Dropout": te["recall_Dropout"], "recall_Dropout_ci_low": rlo, "recall_Dropout_ci_high": rhi,
             "test_recall_Enrolled": te["recall_Enrolled"], "test_recall_Graduate": te["recall_Graduate"],
             "test_f1_Dropout": te["f1_Dropout"], "test_f1_Enrolled": te["f1_Enrolled"],
             "test_f1_Graduate": te["f1_Graduate"]}
        if name in probas_te:
            r["test_dropout_average_precision"] = average_precision_score(t_te == 0, probas_te[name][:, 0])
            r["test_dropout_roc_auc"] = roc_auc_score(t_te == 0, probas_te[name][:, 0])
        r["chosen_system"] = name == chosen
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(M5_DIR / "test_results.csv", index=False)
    cols = ["model", "variant", "valid_macro_f1", "test_macro_f1", "test_macro_f1_ci_low", "test_macro_f1_ci_high",
            "test_accuracy", "test_precision_Dropout", "test_recall_Dropout", "test_recall_Enrolled",
            "test_recall_Graduate"]
    with open(M5_DIR / "test_results.md", "w") as f:
        f.write(f"One-time test-set evaluation ({len(t_te)} students), {datetime.now().date()}, configs locked "
                f"{locked['written']}. 2000-resample bootstrap 95% CI. Chosen system: {NAMES[chosen]}. "
                "valid = the same fits on the official validation set.\n\n" + md_table(res[cols], 3))
    print(res[cols].round(3).to_string(index=False))

    # paired test differences: the chosen system against every other model
    pair_rows = []
    for name in order:
        if name == chosen:
            continue
        lo, hi = bootstrap_ci(t_te, preds_te[chosen], y2=preds_te[name])
        pair_rows.append({"model_a": NAMES[chosen], "model_b": NAMES[name],
                          "test_diff": macro_f1_fast(t_te, preds_te[chosen]) - macro_f1_fast(t_te, preds_te[name]),
                          "ci_low": lo, "ci_high": hi})
    pd.DataFrame(pair_rows).to_csv(M5_DIR / "test_paired.csv", index=False)

    fams = list(locked["final_models"])
    fig, axes = plt.subplots(1, len(fams), figsize=(4.4 * len(fams), 4.2))
    for ax, name in zip(axes, fams):
        plot_confusion(t_te, preds_te[name], f"{NAMES[name]} (test)", ax=ax)
    plt.tight_layout(); plt.savefig(M5_DIR / "confusion_test.png", dpi=130); plt.close()

    # subgroups on the test set for the chosen system (and softmax / forest for reference)
    attrs = subgroup_attributes(s["X"].loc[s["X_test"].index])
    sub_rows = []
    for attr, groups in attrs.items():
        for grp in sorted(set(groups)):
            m = groups == grp
            for name in dict.fromkeys([chosen, "softmax", "forest"]):
                y, tt = preds_te[name][m], t_te[m]
                lo, hi = bootstrap_ci(tt, y)
                rlo, rhi = bootstrap_ci(tt, y, stat=recall_dropout)
                sub_rows.append({"attribute": attr, "group": grp, "n": int(m.sum()), "n_Dropout": int((tt == 0).sum()),
                                 "model": NAMES[name], "macro_f1": macro_f1_fast(tt, y), "macro_f1_ci_low": lo,
                                 "macro_f1_ci_high": hi, "recall_Dropout": recall_dropout(tt, y),
                                 "recall_Dropout_ci_low": rlo, "recall_Dropout_ci_high": rhi,
                                 "precision_Dropout": precision_dropout(tt, y)})
    pd.DataFrame(sub_rows).to_csv(M5_DIR / "test_subgroups.csv", index=False)

    log_path = M5_DIR / "test_log.csv"
    new_log = not log_path.exists()
    with open(log_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_log:
            w.writerow(["timestamp", "command", "python", "sklearn", "test_used", "rerun_flag", "locked_written",
                        "chosen_system", "chosen_test_macro_f1", "seconds"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), "python -m src.test_final", platform.python_version(),
                    sklearn.__version__, 1, int(args.rerun), locked["written"], chosen,
                    round(macro_f1_fast(t_te, preds_te[chosen]), 4), round(time.perf_counter() - start, 1)])
    print(f"Done in {time.perf_counter() - start:.0f} s. Test results in results/m5/test_results.md")


if __name__ == "__main__":
    main()
