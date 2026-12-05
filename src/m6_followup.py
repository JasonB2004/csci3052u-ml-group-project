"""
Milestone 6: follow-up on the parental-education gap (M5 draft section 6.4).

    python -m src.m6_followup           # ~1 min, writes results/m6/
    python -m src.m6_followup --quick   # 3 seeds, 200 bootstrap draws, writes results/m6_quick/

In M5 the chosen model (class-weighted softmax) scored validation macro-F1 0.545 for students whose
mother has higher education against 0.680 for the rest (results/m5/subgroups.csv). M5 promised to
look into this before the final report. This script does that with the tools from Lab 6 Part 5
("Error Analysis") and Lab 9, on development data only:

  1. per-group confusion matrices and per-class scores (Lab 6)
  2. who the missed Dropouts are: feature averages of caught vs missed Dropouts in each group, the
     Lab 6 step of looking at the misclassified examples' features
  3. Dropout-vs-rest ROC curve and AUC per group, and the Lab 6 threshold that catches 80% of each
     group's Dropouts with the false-positive rate it costs
  4. the gap on each of the 10 protected splits (Lab 9: one validation set is one noisy sample,
     so refit on several and look at the spread)
  5. a profile of each group by true class on the 3,760 development students (Week 2 EDA)

Nothing is re-tuned. Every model uses the configs locked in results/m5/locked_config.json, and
the test set is never read: load_protected_splits() keeps the official test rows out, and this
script only ever touches X_train / X_valid.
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
from sklearn.metrics import auc, confusion_matrix, roc_curve

from src.data import CLASS_COLORS, CLASS_ORDER, RANDOM_STATE, load_protected_splits
from src.evaluate import evaluate, plot_confusion
from src.final_experiments import (NAMES, RESULTS_DIR, CutoffRule, bootstrap_ci, fit_model, macro_f1_fast,
                                   md_table, precision_dropout, recall_dropout, subgroup_attributes)

ATTR = "Mother's education"
GROUPS = ["higher education", "no higher education"]   # "unknown" (14 validation students) is too small
GROUP_SHORT = {"higher education": "Mother: higher ed.", "no higher education": "Mother: no higher ed."}
MODELS = ["softmax", "forest"]   # the chosen model and the model it ties with (M5 section 5.2)
PROFILE_COLS = {
    "passed_share_1st_sem": "Share of 1st-sem units passed",
    "Curricular units 1st sem (grade)": "1st-sem grade (0-20)",
    "Curricular units 1st sem (enrolled)": "1st-sem units enrolled",
    "Admission grade": "Admission grade",
    "Age at enrollment": "Age at enrollment",
    "Tuition fees up to date": "Tuition up to date",
    "Scholarship holder": "Scholarship holder",
    "Debtor": "Debtor",
}


def load_locked():
    """
    Returns: the M5 locked configs (dict family -> {"variant", "config"})
    """
    path = RESULTS_DIR / "m5" / "locked_config.json"
    if not path.exists():
        sys.exit("results/m5/locked_config.json is missing. Run python -m src.final_experiments first.")
    with open(path) as f:
        locked = json.load(f)
    if locked.get("quick"):
        sys.exit("locked_config.json comes from a --quick run. Run the full python -m src.final_experiments first.")
    return locked["final_models"]


def raw_features(s, which):
    """
    Parameters:
        `s` - splits dict from load_protected_splits()
        `which` - "train" or "valid" (never "test")
    Returns: un-normalized design-matrix rows for that part, with the passed share added
    """
    if which not in ("train", "valid"):
        raise ValueError("the M6 follow-up only reads the train and validation parts, never the test set")
    X_raw = s["X"].loc[s[f"X_{which}"].index].copy()
    X_raw["passed_share_1st_sem"] = CutoffRule.passed_share(X_raw)
    return X_raw


def fit_predict(family, final, s, seed):
    """
    Fit a locked config on the training part of split `s` and score its validation part.

    Returns: (predicted labels, P(Dropout) or None)
    """
    model, _, _ = fit_model(family, final[family]["config"], final[family]["variant"],
                            s["X_train"], s["t_train"], seed)
    y = np.asarray(model.predict(s["X_valid"]))
    p = np.asarray(model.predict_proba(s["X_valid"]))[:, 0] if hasattr(model, "predict_proba") else None
    return y, p


def group_scores(t, y, n_boot):
    """
    Parameters:
        `t`, `y` - true and predicted labels for one group
        `n_boot` - bootstrap draws for the 95% intervals
    Returns: dict of macro-F1, per-class recall, Dropout precision, with intervals for the main ones
    """
    ev = evaluate(t, y)
    f_lo, f_hi = bootstrap_ci(t, y, n_boot=n_boot)
    r_lo, r_hi = bootstrap_ci(t, y, stat=recall_dropout, n_boot=n_boot)
    out = {"n": len(t), "n_Dropout": int((t == 0).sum()), "n_Enrolled": int((t == 1).sum()),
           "n_Graduate": int((t == 2).sum()), "macro_f1": ev["macro_f1"], "macro_f1_ci_low": f_lo,
           "macro_f1_ci_high": f_hi, "recall_Dropout": ev["recall_Dropout"], "recall_Dropout_ci_low": r_lo,
           "recall_Dropout_ci_high": r_hi, "precision_Dropout": precision_dropout(t, y),
           "recall_Enrolled": ev["recall_Enrolled"], "recall_Graduate": ev["recall_Graduate"],
           "accuracy": ev["accuracy"]}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="3 seeds and 200 bootstrap draws (smoke test)")
    args = parser.parse_args()
    start = time.perf_counter()
    out = RESULTS_DIR / ("m6_quick" if args.quick else "m6")
    out.mkdir(parents=True, exist_ok=True)
    seeds = [0, 1, 2] if args.quick else list(range(10))
    n_boot = 200 if args.quick else 2000
    final = load_locked()

    # -----------------------------------------------------------------------
    # official (seed 42) validation set: the same fits M5 reported
    # -----------------------------------------------------------------------
    s = load_protected_splits(RANDOM_STATE)
    t_va = s["t_valid"].to_numpy()
    X_raw_va = raw_features(s, "valid")
    groups = subgroup_attributes(X_raw_va)[ATTR]
    preds, probas = {}, {}
    for fam in MODELS:
        preds[fam], probas[fam] = fit_predict(fam, final, s, RANDOM_STATE)

    # 1. per-group scores and confusion matrices (Lab 6)
    score_rows, cm_rows = [], []
    for fam in MODELS:
        for g in GROUPS:
            m = groups == g
            score_rows.append({"model": NAMES[fam], "group": g, **group_scores(t_va[m], preds[fam][m], n_boot)})
            cm = confusion_matrix(t_va[m], preds[fam][m], labels=[0, 1, 2])
            for i, true in enumerate(CLASS_ORDER):
                for j, pred in enumerate(CLASS_ORDER):
                    cm_rows.append({"model": NAMES[fam], "group": g, "true": true, "predicted": pred,
                                    "count": int(cm[i, j]), "row_share": cm[i, j] / max(cm[i].sum(), 1)})
    scores = pd.DataFrame(score_rows)
    scores.to_csv(out / "parent_ed_scores.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(out / "parent_ed_confusion.csv", index=False)

    # consistency check against M5: same fit, same students, so the same macro-F1
    m5 = pd.read_csv(RESULTS_DIR / "m5" / "subgroups.csv")
    for fam in MODELS:
        for g in GROUPS:
            ours = scores.query("model == @NAMES[@fam] and group == @g")["macro_f1"].item()
            theirs = m5.query("attribute == @ATTR and group == @g and model == @NAMES[@fam]")["macro_f1"]
            if len(theirs) and abs(ours - theirs.item()) > 1e-9:
                sys.exit(f"{NAMES[fam]} / {g}: macro-F1 {ours:.4f} does not match results/m5 ({theirs.item():.4f})")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, g in zip(axes, GROUPS):
        m = groups == g
        plot_confusion(t_va[m], preds["softmax"][m], f"{GROUP_SHORT[g]} (n = {m.sum()})", ax=ax)
    fig.suptitle("Softmax (class-weighted), official validation set: confusion by mother's education")
    fig.tight_layout()
    fig.savefig(out / "parent_ed_confusion.png", dpi=150)
    plt.close(fig)

    # 2. who are the missed Dropouts? (Lab 6: compare the features of misclassified examples)
    mis_rows = []
    y = preds["softmax"]
    for g in GROUPS:
        for outcome, mask in [("caught", (t_va == 0) & (y == 0)), ("missed", (t_va == 0) & (y != 0))]:
            m = (groups == g) & mask
            row = {"group": g, "true_Dropouts": outcome, "n": int(m.sum()),
                   "predicted_Enrolled": int(((groups == g) & (t_va == 0) & (y == 1)).sum()) if outcome == "missed" else 0,
                   "predicted_Graduate": int(((groups == g) & (t_va == 0) & (y == 2)).sum()) if outcome == "missed" else 0}
            for col in PROFILE_COLS:
                row[col] = float(np.nanmean(X_raw_va.loc[m, col])) if m.any() else np.nan
            mis_rows.append(row)
    mis = pd.DataFrame(mis_rows)
    mis.to_csv(out / "parent_ed_missed_dropouts.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    bins = np.linspace(0, 1, 11)
    for ax, g in zip(axes, GROUPS):
        for outcome, mask, color in [("caught", (t_va == 0) & (y == 0), CLASS_COLORS["Dropout"]),
                                     ("missed", (t_va == 0) & (y != 0), "#777777")]:
            vals = X_raw_va.loc[(groups == g) & mask, "passed_share_1st_sem"].dropna()
            ax.hist(vals, bins=bins, alpha=0.6, color=color, label=f"{outcome} (n = {len(vals)})")
        ax.set_title(f"True Dropouts, {GROUP_SHORT[g]}")
        ax.set_xlabel("Share of 1st-semester units passed (0 units enrolled: not shown)")
        ax.legend()
    axes[0].set_ylabel("Students")
    fig.tight_layout()
    fig.savefig(out / "parent_ed_missed_dropouts.png", dpi=150)
    plt.close(fig)

    # 3. ROC per group and the Lab 6 threshold for 80% Dropout recall
    roc_rows = []
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for g, ls in zip(GROUPS, ["-", "--"]):
        m = groups == g
        fpr, tpr, thr = roc_curve(t_va[m] == 0, probas["softmax"][m])
        j = int(np.argmin(np.abs(tpr - 0.8)))
        roc_rows.append({"group": g, "n": int(m.sum()), "n_Dropout": int((t_va[m] == 0).sum()),
                         "auc_Dropout": auc(fpr, tpr), "threshold_for_80pct_recall": float(min(thr[j], 1.0)),
                         "tpr_at_threshold": float(tpr[j]), "fpr_at_threshold": float(fpr[j])})
        ax.plot(fpr, tpr, ls, label=f"{GROUP_SHORT[g]} (AUC {auc(fpr, tpr):.2f})")
        ax.plot(fpr[j], tpr[j], "o", color=ax.lines[-1].get_color())
    ax.plot([0, 1], [0, 1], ":", color="#999999")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (Dropout recall)")
    ax.set_title("Dropout vs rest, softmax, by mother's education")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "parent_ed_roc.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(roc_rows).to_csv(out / "parent_ed_roc.csv", index=False)

    # -----------------------------------------------------------------------
    # 4. the gap on each of the 10 protected splits (Lab 9)
    # -----------------------------------------------------------------------
    split_rows = []
    for seed in seeds:
        s_k = s if seed == RANDOM_STATE else load_protected_splits(seed)
        t_k = s_k["t_valid"].to_numpy()
        g_k = subgroup_attributes(raw_features(s_k, "valid"))[ATTR]
        for fam in MODELS:
            y_k, _ = fit_predict(fam, final, s_k, seed)
            row = {"split_seed": seed, "model": NAMES[fam]}
            for g, key in zip(GROUPS, ["he", "no_he"]):
                m = g_k == g
                row[f"n_{key}"] = int(m.sum())
                row[f"n_Dropout_{key}"] = int((t_k[m] == 0).sum())
                row[f"macro_f1_{key}"] = macro_f1_fast(t_k[m], y_k[m])
                row[f"recall_Dropout_{key}"] = recall_dropout(t_k[m], y_k[m])
                row[f"recall_Enrolled_{key}"] = evaluate(t_k[m], y_k[m])["recall_Enrolled"]
            row["gap_macro_f1"] = row["macro_f1_no_he"] - row["macro_f1_he"]
            row["gap_recall_Dropout"] = row["recall_Dropout_no_he"] - row["recall_Dropout_he"]
            split_rows.append(row)
    splits = pd.DataFrame(split_rows)
    splits.to_csv(out / "parent_ed_splits.csv", index=False)
    split_summary = []
    for fam in MODELS:
        d = splits[splits["model"] == NAMES[fam]]
        split_summary.append({
            "model": NAMES[fam], "splits": len(d),
            "macro_f1_he_mean": d["macro_f1_he"].mean(), "macro_f1_he_std": d["macro_f1_he"].std(),
            "macro_f1_no_he_mean": d["macro_f1_no_he"].mean(), "macro_f1_no_he_std": d["macro_f1_no_he"].std(),
            "gap_mean": d["gap_macro_f1"].mean(), "gap_std": d["gap_macro_f1"].std(),
            "splits_with_gap_above_0": int((d["gap_macro_f1"] > 0).sum()),
            "gap_recall_Dropout_mean": d["gap_recall_Dropout"].mean(),
            "gap_recall_Dropout_std": d["gap_recall_Dropout"].std(),
            "n_he_mean": d["n_he"].mean(), "n_Dropout_he_mean": d["n_Dropout_he"].mean()})
    split_summary = pd.DataFrame(split_summary)
    split_summary.to_csv(out / "parent_ed_splits_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    d = splits[splits["model"] == NAMES["softmax"]]
    x = np.arange(len(d))
    ax.plot(x, d["macro_f1_no_he"], "o-", color="#1baf7a", label=GROUP_SHORT["no higher education"])
    ax.plot(x, d["macro_f1_he"], "s--", color="#eb6834", label=GROUP_SHORT["higher education"])
    ax.set_xticks(x, [str(v) for v in d["split_seed"]])
    ax.set_xlabel("Protected split seed")
    ax.set_ylabel("Validation macro-F1")
    ax.set_title("Softmax, macro-F1 by mother's education on each split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "parent_ed_splits.png", dpi=150)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # 5. group profile by true class, development rows only (official train + valid)
    # -----------------------------------------------------------------------
    dev_raw = pd.concat([raw_features(s, "train"), X_raw_va])
    dev_t = np.concatenate([s["t_train"].to_numpy(), t_va])
    dev_g = subgroup_attributes(dev_raw)[ATTR]
    prof_rows = []
    for g in GROUPS:
        m_g = dev_g == g
        for k, cls in enumerate(CLASS_ORDER):
            m = m_g & (dev_t == k)
            row = {"group": g, "true_class": cls, "n": int(m.sum()), "share_of_group": m.sum() / m_g.sum()}
            for col in PROFILE_COLS:
                row[col] = float(np.nanmean(dev_raw.loc[m, col]))
            prof_rows.append(row)
    profile = pd.DataFrame(prof_rows)
    profile.to_csv(out / "parent_ed_profile.csv", index=False)

    # -----------------------------------------------------------------------
    # summary + log
    # -----------------------------------------------------------------------
    with open(out / "parent_ed_summary.md", "w") as f:
        f.write("# Parental-education follow-up (M6)\n\nWritten by `python -m src.m6_followup`. "
                "Validation data only; the test set is not read.\n\n")
        f.write("## Official validation set, per-group scores\n\n")
        f.write(md_table(scores[["model", "group", "n", "n_Dropout", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high",
                                 "recall_Dropout", "precision_Dropout", "recall_Enrolled", "recall_Graduate"]]))
        f.write("\n## Missed vs caught Dropouts (softmax)\n\n")
        f.write(md_table(mis[["group", "true_Dropouts", "n", "predicted_Enrolled", "predicted_Graduate",
                              "passed_share_1st_sem", "Curricular units 1st sem (grade)", "Tuition fees up to date"]]))
        f.write("\n## ROC and the Lab 6 threshold for 80% Dropout recall (softmax)\n\n")
        f.write(md_table(pd.DataFrame(roc_rows)))
        f.write(f"\n## The gap on {len(seeds)} protected splits\n\n")
        f.write(md_table(split_summary))
        f.write("\n## Group profile by true class (3,760 development students)\n\n")
        f.write(md_table(profile[["group", "true_class", "n", "share_of_group", "passed_share_1st_sem",
                                  "Curricular units 1st sem (grade)", "Tuition fees up to date", "Scholarship holder"]]))

    log_path = out / "experiment_log.csv"
    new_log = not log_path.exists()
    with open(log_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_log:
            w.writerow(["timestamp", "command", "python", "sklearn", "test_used", "seeds",
                        "softmax_gap_mean", "softmax_gap_std", "seconds"])
        sm = split_summary.iloc[0]
        w.writerow([datetime.now().isoformat(timespec="seconds"),
                    "python -m src.m6_followup" + (" --quick" if args.quick else ""), platform.python_version(),
                    sklearn.__version__, 0, len(seeds), round(sm["gap_mean"], 4), round(sm["gap_std"], 4),
                    round(time.perf_counter() - start, 1)])
    print(md_table(split_summary[["model", "splits", "macro_f1_he_mean", "macro_f1_no_he_mean", "gap_mean",
                                  "gap_std", "splits_with_gap_above_0"]]))
    print(f"Done in {time.perf_counter() - start:.0f} s. Results in {out.relative_to(RESULTS_DIR.parent)}/")


if __name__ == "__main__":
    main()
