"""
Milestone 5: final experiments and analysis.

    python -m src.final_experiments           # full run, ~10 min, writes results/m5/
    python -m src.final_experiments --quick   # smoke test: small grids, 3 seeds, writes results/m5_quick/

The rules were fixed before the first run (milestone_5/experiment_log.md):
  - hyperparameters are tuned on the official (seed 42) validation set only (W4 p.76, W3 p.43)
  - every final config is refit, without re-tuning, on 10 protected splits. load_protected_splits()
    keeps the official test rows out of every train/valid set (the M4 seed runs didn't)
  - in each family we keep the simplest config within one seed-std of the best
  - the test set is NOT scored here. src/test_final.py does that once, after this script
    writes results/m5/locked_config.json (Week 3 p.51-52)

Sections: 1 benchmarks, 2 tuning, 3 imbalance, 4 main comparison + uncertainty, 5 error analysis,
6 sensitivity / robustness / ablation, 7 subgroups, 8 locked config + logs.
"""
import argparse
import csv
import json
import platform
import time
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from src.compare_models import SHOW_COLS
from src.data import (CLASS_ORDER, HIGHER_ED_CODES, RANDOM_STATE, REPO_ROOT, clean, cohort_ids,
                      continuous_cols, drop_feature_group, load_protected_splits, load_raw, normalize,
                      undersample)
from src.evaluate import evaluate, plot_confusion
from src.models import SoftmaxRegression

RESULTS_DIR = REPO_ROOT / "results"

NAMES = {"majority": "Majority class", "stratified": "Stratified random",
         "cutoff": "Units-passed cutoff rule", "softmax": "Softmax regression", "knn": "kNN",
         "tree": "Decision tree", "forest": "Random forest"}
LEARNED = ["softmax", "knn", "tree", "forest"]
# order used by rule 6 (prefer the simpler family when two are within noise)
SIMPLICITY = ["cutoff", "softmax", "knn", "tree", "forest"]
M2_SUCCESS_BAR = 0.272

RUN_LOG = []   # one row per model fit, saved as run_log.csv


# ---------------------------------------------------------------------------
# search spaces
# ---------------------------------------------------------------------------

def search_spaces(quick):
    """
    Parameters:
        `quick` - smaller grids for the smoke test
    Returns: dict of family -> list of configs (softmax is expanded later from snapshots)
    """
    if quick:
        return {
            "softmax": {"alphas": [0.3], "lambdas": [0, 1e-3], "iters": [500, 1000, 2000]},
            "knn": [{"k": k, "metric": m} for m in ["euclidean"] for k in range(1, 30, 4)],
            "tree": [{"criterion": c, "max_depth": d, "min_samples_split": s}
                     for c in ["entropy"] for d in [3, 6, 12] for s in [2, 32, 128]],
            "forest": [{"n_estimators": n, "max_features": f, "max_depth": d, "min_samples_leaf": 1}
                       for n in [50] for f in ["sqrt", None] for d in [None, 12]],
            "cutoff": [{"a": float(a), "b": float(b)} for a in np.arange(0, 1.01, 0.1).round(2)
                       for b in np.arange(0, 1.01, 0.1).round(2) if a <= b],
        }
    return {
        # W4 p.90 grid for the learning rate; lambda as in M3 plus smaller values, and the
        # number of steps (W5 p.26) as a hyperparameter instead of a fixed 5,000
        "softmax": {"alphas": [0.3, 0.1], "lambdas": [0, 1e-4, 1e-3, 1e-2],
                    "iters": [500, 1000, 2000, 5000, 10000]},
        # the M4 Lab 3 grid: odd k up to sqrt(N) ~ 55 (W3 p.43), Euclidean and cosine
        "knn": [{"k": k, "metric": m} for m in ["euclidean", "cosine"] for k in range(1, 57, 2)],
        # the M4 Lab 4 grid
        "tree": [{"criterion": c, "max_depth": d, "min_samples_split": s}
                 for c in ["entropy", "gini"]
                 for d in [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30]
                 for s in [2, 4, 8, 16, 32, 64, 128, 256, 512]],
        # Lab 9: random forests average many trees to cut variance. max_features=None means
        # every split sees every feature, which is plain bagged trees (the M4 plan)
        "forest": [{"n_estimators": n, "max_features": f, "max_depth": d, "min_samples_leaf": l}
                   for n in [50, 100, 200, 500] for f in ["sqrt", 0.3, None]
                   for d in [None, 8, 12, 16] for l in [1, 5]],
        # what an advisor could do by hand: thresholds on the share of 1st-semester units passed
        "cutoff": [{"a": float(a), "b": float(b)} for a in np.arange(0, 1.01, 0.05).round(2)
                   for b in np.arange(0, 1.01, 0.05).round(2) if a <= b],
    }


def complexity(family, cfg):
    """
    Sort key for rule 4 (simplest config within noise of the best): smaller = simpler.

    Parameters:
        `family` - model family
        `cfg` - a config dict
    Returns: a tuple
    """
    if family == "softmax":     # more weight decay and fewer steps = a smaller, smoother model
        return (-cfg["lam"], cfg["n_iters"], -cfg["alpha"])
    if family == "knn":         # bigger k = smoother boundary (W3 p.40)
        return (-cfg["k"], cfg["metric"] != "euclidean")
    if family == "tree":        # shallower, and more samples needed to split
        return (cfg["max_depth"], -cfg["min_samples_split"], cfg["criterion"] != "entropy")
    if family == "forest":
        depth = cfg["max_depth"] if cfg["max_depth"] is not None else 999
        mf = {"sqrt": 0, 0.3: 1, None: 2}[cfg["max_features"]]
        return (cfg["n_estimators"], depth, -cfg["min_samples_leaf"], mf)
    return (0,)


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------

class CutoffRule:
    """
    Task-specific benchmark: what an advising office could do with a spreadsheet.
    p = (1st-semester units approved) / (units enrolled)
        p < a       -> Dropout
        a <= p < b  -> Enrolled
        p >= b      -> Graduate
    Students with 0 enrolled units (the Course 171 recording gap, M2 3.4) get the most
    common class among such students in the training set.

    Parameters:
        `a`, `b` - the two thresholds (tuned on validation like every other hyperparameter)
    """

    def __init__(self, a=0.5, b=0.9):
        self.a, self.b = a, b

    @staticmethod
    def passed_share(X_raw):
        enrolled = X_raw["Curricular units 1st sem (enrolled)"].to_numpy(dtype=float)
        approved = X_raw["Curricular units 1st sem (approved)"].to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(enrolled > 0, np.clip(approved / enrolled, 0, 1), np.nan)

    def fit(self, X_raw, t):
        p = self.passed_share(X_raw)
        t = np.asarray(t)
        self.no_units_class = int(np.bincount(t[np.isnan(p)], minlength=3).argmax()) if np.isnan(p).any() else 2
        return self

    def predict(self, X_raw):
        p = self.passed_share(X_raw)
        y = np.where(p < self.a, 0, np.where(p < self.b, 1, 2))
        y[np.isnan(p)] = self.no_units_class
        return y


def make_model(family, cfg, variant="none"):
    """
    Parameters:
        `family` - "cutoff", "softmax", "knn", "tree" or "forest"
        `cfg` - hyperparameters
        `variant` - "none", "undersampled" (handled by the caller) or "balanced" (class weights)
    Returns: an unfitted model with fit / predict (and predict_proba except the cutoff rule)
    """
    cw = "balanced" if variant == "balanced" else None
    if family == "cutoff":
        return CutoffRule(cfg["a"], cfg["b"])
    if family == "softmax":
        return SoftmaxRegression(alpha=cfg["alpha"], lam=cfg["lam"], n_iters=cfg["n_iters"], class_weight=cw)
    if family == "knn":
        return KNeighborsClassifier(n_neighbors=cfg["k"], metric=cfg["metric"])
    if family == "tree":
        return DecisionTreeClassifier(criterion=cfg["criterion"], max_depth=cfg["max_depth"],
                                      min_samples_split=cfg["min_samples_split"], class_weight=cw,
                                      random_state=RANDOM_STATE)
    if family == "forest":
        return RandomForestClassifier(n_estimators=cfg["n_estimators"], max_features=cfg["max_features"],
                                      max_depth=cfg["max_depth"], min_samples_leaf=cfg["min_samples_leaf"],
                                      class_weight=cw, random_state=RANDOM_STATE, n_jobs=-1)
    raise ValueError(family)


def part(s, family, which, drop_group=None):
    """
    Parameters:
        `s` - splits dict
        `family` - the cutoff rule reads raw unit counts, every other model the normalized matrix
        `which` - "train", "valid" or "test"
        `drop_group` - optional FEATURE_GROUPS key to remove (ablations)
    Returns: (X, t) for that part of the split
    """
    X = s[f"X_{which}"]
    if family == "cutoff":
        X = s["X"].loc[X.index]
    if drop_group:
        X = drop_feature_group(X, drop_group)
    return X, s[f"t_{which}"]


def fit_model(family, cfg, variant, X_train, t_train, seed):
    """
    Parameters:
        `family`, `cfg`, `variant` - see make_model()
        `X_train`, `t_train` - training data
        `seed` - split seed, also used for the undersampling draw
    Returns: (fitted model, n_train, fit seconds)
    """
    if variant == "undersampled":
        # Lab 2 undersampling, training split only
        X_train, t_train = undersample(X_train, t_train, seed=seed)
    model = make_model(family, cfg, variant)
    start = time.perf_counter()
    model.fit(X_train, t_train)
    return model, len(t_train), time.perf_counter() - start


def scores_row(experiment, family, variant, cfg, seed, n_train, train_f1, t_valid, y_valid, extra=None):
    """
    Score one fit, add it to the run log and return the row.

    Parameters:
        `experiment` - which part of the script produced the fit
        `family`, `variant`, `cfg` - what was fitted
        `seed` - split seed
        `n_train` - training rows actually used
        `train_f1` - training macro-F1 (or None)
        `t_valid`, `y_valid` - evaluation labels and predictions
        `extra` - optional dict of extra columns
    Returns: dict
    """
    va = evaluate(t_valid, y_valid)
    r = {"experiment": experiment, "model": family, "variant": variant, "config": json.dumps(cfg),
         "split_seed": seed, "n_train": n_train, "train_macro_f1": train_f1,
         "valid_macro_f1": va["macro_f1"], "valid_accuracy": va["accuracy"]}
    for c in CLASS_ORDER:
        r[f"precision_{c}"] = va[f"precision_{c}"]
        r[f"recall_{c}"] = va[f"recall_{c}"]
        r[f"f1_{c}"] = va[f"f1_{c}"]
    if extra:
        r.update(extra)
    RUN_LOG.append(r)
    return r


# ---------------------------------------------------------------------------
# uncertainty
# ---------------------------------------------------------------------------

def macro_f1_fast(t, y):
    """
    Macro-F1 from a 3x3 confusion matrix (same answer as evaluate()["macro_f1"], much faster,
    for the bootstrap). A class with no true and no predicted examples gets F1 = 0.
    """
    cm = np.bincount(3 * t + y, minlength=9).reshape(3, 3)
    tp = np.diag(cm)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    return np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0))


def recall_dropout(t, y):
    pos = t == 0
    return np.nan if pos.sum() == 0 else np.mean(y[pos] == 0)


def precision_dropout(t, y):
    flagged = y == 0
    return np.nan if flagged.sum() == 0 else np.mean(t[flagged] == 0)


def bootstrap_ci(t, y, stat=macro_f1_fast, y2=None, n_boot=2000, seed=RANDOM_STATE):
    """
    Percentile bootstrap: resample the evaluation students with replacement n_boot times.
    With `y2`, returns the CI of stat(t, y) - stat(t, y2) on the same resamples (paired).

    Parameters:
        `t` - true labels (array)
        `y` - predictions (array)
        `stat` - function (t, y) -> number
        `y2` - optional second model's predictions
        `n_boot` - number of resamples
        `seed` - resampling seed
    Returns: (low, high) of the 95% interval
    """
    t, y = np.asarray(t), np.asarray(y)
    y2 = None if y2 is None else np.asarray(y2)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(t), len(t))
        v = stat(t[i], y[i])
        if y2 is not None:
            v -= stat(t[i], y2[i])
        vals.append(v)
    vals = np.array(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:   # e.g. Dropout precision for a model that never predicts Dropout
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ---------------------------------------------------------------------------
# tuning
# ---------------------------------------------------------------------------

def grid_search(family, configs, s, variant="none", experiment="tuning"):
    """
    The Lab 3 / Lab 4 helpers generalized: fit every config on the official training split
    and score it on validation with our primary metric.

    Parameters:
        `family` - model family
        `configs` - list of config dicts (for softmax: the dict of alphas / lambdas / iters)
        `s` - the official split
        `variant` - imbalance variant
        `experiment` - label for the run log
    Returns: list of {"config", "train_macro_f1", "valid_macro_f1"} rows
    """
    X_tr, t_tr = part(s, family, "train")
    X_va, t_va = part(s, family, "valid")
    if variant == "undersampled":
        X_tr, t_tr = undersample(X_tr, t_tr, seed=RANDOM_STATE)
    rows = []
    if family == "softmax":
        # one long run per (alpha, lambda), scored at every stopping point via snapshots
        for alpha in configs["alphas"]:
            for lam in configs["lambdas"]:
                model = SoftmaxRegression(alpha=alpha, lam=lam, n_iters=max(configs["iters"]),
                                          class_weight="balanced" if variant == "balanced" else None,
                                          snapshot_iters=configs["iters"]).fit(X_tr, t_tr)
                for n_iters, W in model.snapshots.items():
                    cfg = {"alpha": alpha, "lam": lam, "n_iters": n_iters}
                    tr = evaluate(t_tr, model.predict_with(X_tr, W))["macro_f1"]
                    r = scores_row(experiment, family, variant, cfg, RANDOM_STATE, len(t_tr), tr,
                                   t_va, model.predict_with(X_va, W))
                    rows.append({"config": cfg, "train_macro_f1": tr, "valid_macro_f1": r["valid_macro_f1"]})
        return rows
    for cfg in configs:
        model = make_model(family, cfg, variant).fit(X_tr, t_tr)
        tr = evaluate(t_tr, model.predict(X_tr))["macro_f1"]
        r = scores_row(experiment, family, variant, cfg, RANDOM_STATE, len(t_tr), tr, t_va, model.predict(X_va))
        rows.append({"config": cfg, "train_macro_f1": tr, "valid_macro_f1": r["valid_macro_f1"]})
    return rows


def seed_runs(family, cfg, variant, seeds, splits, experiment, drop_group=None):
    """
    Refit one fixed config on every protected split (no re-tuning).

    Parameters:
        `family`, `cfg`, `variant` - what to fit
        `seeds` - split seeds
        `splits` - dict seed -> splits (cache)
        `experiment` - label for the run log
        `drop_group` - optional feature group to remove (ablations)
    Returns: DataFrame with one row per seed
    """
    rows = []
    for seed in seeds:
        s = splits[seed]
        X_tr, t_tr = part(s, family, "train", drop_group)
        X_va, t_va = part(s, family, "valid", drop_group)
        model, n, sec = fit_model(family, cfg, variant, X_tr, t_tr, seed)
        tr = evaluate(t_tr, model.predict(X_tr))["macro_f1"] if variant != "undersampled" else np.nan
        rows.append(scores_row(experiment, family, variant, cfg, seed, n, tr, t_va, model.predict(X_va),
                               {"fit_seconds": sec, "drop_group": drop_group or ""}))
    return pd.DataFrame(rows)


def pick_simplest(family, rows, std):
    """
    Rule 4: among configs within `std` of the best validation macro-F1, take the simplest.

    Parameters:
        `family` - model family
        `rows` - grid_search() output
        `std` - the seed std of the best config
    Returns: (chosen row, best row)
    """
    best = max(rows, key=lambda r: r["valid_macro_f1"])
    if family == "cutoff":
        return best, best
    near = [r for r in rows if r["valid_macro_f1"] >= best["valid_macro_f1"] - std]
    return min(near, key=lambda r: complexity(family, r["config"])), best


def paired(a, b):
    """
    Parameters:
        `a`, `b` - per-seed validation macro-F1 Series indexed by split seed
    Returns: dict with wins of a over b, mean and std of the differences
    """
    d = (a - b).dropna()
    return {"a_wins": int((d > 0).sum()), "n_seeds": len(d), "mean_diff": d.mean(), "std_diff": d.std()}


def md_table(df, floatfmt=3):
    """
    Parameters:
        `df` - a DataFrame
        `floatfmt` - decimals
    Returns: the DataFrame as a Markdown table string
    """
    show = df.copy()
    for c in show.columns:
        if pd.api.types.is_float_dtype(show[c]):
            show[c] = show[c].round(floatfmt)
    show = show.astype(object).where(show.notna(), "-")
    lines = ["| " + " | ".join(str(c) for c in show.columns) + " |", "|" + "---|" * len(show.columns)]
    lines += ["| " + " | ".join(str(v) for v in r.values) + " |" for _, r in show.iterrows()]
    return "\n".join(lines) + "\n"


def subgroup_attributes(X_raw):
    """
    The subgroups from the M2 plan (section 7.6 / 12), built from the raw design matrix. Parent
    education is "higher education" vs not (M2 section 9 says to compare large groups), with the
    Unknown code (34) kept as its own group.

    Parameters:
        `X_raw` - un-normalized design-matrix rows (load_protected_splits()["X"].loc[rows])
    Returns: dict attribute -> array of group labels, one per row
    """
    def higher_ed(prefix):
        cols = [f"{prefix}_{c}" for c in HIGHER_ED_CODES if f"{prefix}_{c}" in X_raw.columns]
        unknown = X_raw.get(f"{prefix}_34", pd.Series(0, index=X_raw.index)) == 1
        he = X_raw[cols].sum(axis=1) > 0
        return np.where(he, "higher education", np.where(unknown, "unknown", "no higher education"))

    age = X_raw["Age at enrollment"]
    return {
        "Gender": np.where(X_raw["Gender"] == 1, "male", "female"),
        "Scholarship holder": np.where(X_raw["Scholarship holder"] == 1, "yes", "no"),
        "Debtor": np.where(X_raw["Debtor"] == 1, "yes", "no"),
        "Tuition fees up to date": np.where(X_raw["Tuition fees up to date"] == 1, "yes", "no"),
        "Previous qualification": np.where(X_raw["Previous qualification_1"] == 1, "secondary", "other"),
        "Mother's education": higher_ed("Mother's qualification"),
        "Father's education": higher_ed("Father's qualification"),
        "Age at enrollment": np.where(age <= 19, "17-19", np.where(age <= 24, "20-24", "25+")),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small grids and 3 seeds (smoke test)")
    args = parser.parse_args()

    start = time.perf_counter()
    out = RESULTS_DIR / ("m5_quick" if args.quick else "m5")
    out.mkdir(parents=True, exist_ok=True)
    seeds = [0, 1, 2] if args.quick else list(range(10))
    n_boot = 200 if args.quick else 2000
    spaces = search_spaces(args.quick)
    timings = {}

    def tick(label, t0):
        timings[label] = round(time.perf_counter() - t0, 1)
        print(f"[{label}] {timings[label]} s")

    splits = {RANDOM_STATE: load_protected_splits(RANDOM_STATE)}
    for seed in seeds:
        splits[seed] = load_protected_splits(seed)
    s = splits[RANDOM_STATE]
    t_va = s["t_valid"].to_numpy()
    print("official train / valid / test:", len(s["X_train"]), len(s["X_valid"]), len(s["X_test"]),
          "(test not scored here)")

    # -----------------------------------------------------------------------
    # 1-2. benchmarks and tuning (official validation), then rule 4 per family
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    grids, std_best, chosen_cfg, best_cfg, tuning_rows = {}, {}, {}, {}, []
    for family in ["cutoff", "softmax", "knn", "tree", "forest"]:
        f0 = time.perf_counter()
        rows = grid_search(family, spaces[family], s)
        grids[family] = rows
        best = max(rows, key=lambda r: r["valid_macro_f1"])
        best_seeds = seed_runs(family, best["config"], "none", seeds, splits, "best-config seeds")
        std_best[family] = best_seeds["valid_macro_f1"].std()
        chosen, _ = pick_simplest(family, rows, std_best[family])
        chosen_cfg[family], best_cfg[family] = chosen["config"], best["config"]
        pd.DataFrame([{**r["config"], "train_macro_f1": r["train_macro_f1"], "valid_macro_f1": r["valid_macro_f1"]}
                      for r in rows]).to_csv(out / f"grid_{family}.csv", index=False)
        tuning_rows.append({
            "model": NAMES[family], "configs_tried": len(rows), "search_seconds": round(time.perf_counter() - f0, 1),
            "best_config": json.dumps(best["config"]), "best_valid_macro_f1": best["valid_macro_f1"],
            "best_seed_mean": best_seeds["valid_macro_f1"].mean(), "best_seed_std": std_best[family],
            "chosen_config (rule 4)": json.dumps(chosen["config"]), "chosen_valid_macro_f1": chosen["valid_macro_f1"],
            "chosen_train_macro_f1": chosen["train_macro_f1"]})
        print(f"{NAMES[family]}: best {best['config']} {best['valid_macro_f1']:.4f}, "
              f"seed std {std_best[family]:.4f}, chosen {chosen['config']} {chosen['valid_macro_f1']:.4f}")
    tuning = pd.DataFrame(tuning_rows)
    tuning.to_csv(out / "tuning_summary.csv", index=False)
    with open(out / "tuning_summary.md", "w") as f:
        f.write("Tuning on the official validation set (seed 42). Rule 4: simplest config within one "
                "seed-std of the best. Test set not used.\n\n" + md_table(tuning, 4))
    tick("tuning", t0)

    # -----------------------------------------------------------------------
    # 3. imbalance: none / undersampled / balanced weights, each re-tuned, 10 seeds (rule 5)
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    variant_cfg = {}
    variant_seeds = {}
    for family in LEARNED:
        variant_cfg[(family, "none")] = chosen_cfg[family]
        variant_seeds[(family, "none")] = seed_runs(family, chosen_cfg[family], "none", seeds, splits, "final seeds")
        variants = ["undersampled"] + ([] if family == "knn" else ["balanced"])   # kNN has no class weights
        for variant in variants:
            c = chosen_cfg[family]
            if family == "softmax":
                space = {"alphas": [c["alpha"]], "lambdas": spaces["softmax"]["lambdas"],
                         "iters": spaces["softmax"]["iters"]}
            elif family == "forest":   # keep the number of trees and features, re-tune the size of each tree
                space = [dict(c, max_depth=d, min_samples_leaf=l)
                         for d in sorted({cfg["max_depth"] for cfg in spaces["forest"]}, key=lambda v: v or 999)
                         for l in sorted({cfg["min_samples_leaf"] for cfg in spaces["forest"]})]
            else:
                space = spaces[family]
            rows = grid_search(family, space, s, variant, experiment=f"tuning {variant}")
            vchosen, _ = pick_simplest(family, rows, std_best[family])
            variant_cfg[(family, variant)] = vchosen["config"]
            variant_seeds[(family, variant)] = seed_runs(family, vchosen["config"], variant, seeds, splits,
                                                         f"imbalance {variant}")
    imb_rows, final = [], {}
    for family in LEARNED:
        base = variant_seeds[(family, "none")].set_index("split_seed")["valid_macro_f1"]
        best_variant, best_gain = "none", None
        for (fam, variant), df in variant_seeds.items():
            if fam != family:
                continue
            vals = df.set_index("split_seed")["valid_macro_f1"]
            p = paired(vals, base) if variant != "none" else {"a_wins": np.nan, "mean_diff": 0.0, "std_diff": np.nan}
            imb_rows.append({"model": NAMES[family], "variant": variant, "config": json.dumps(variant_cfg[(fam, variant)]),
                             "n_train": int(df["n_train"].iloc[0]),
                             "valid_macro_f1_mean": vals.mean(), "valid_macro_f1_std": vals.std(),
                             "gain_vs_none_mean": p["mean_diff"], "gain_vs_none_std": p["std_diff"],
                             "wins_vs_none": p["a_wins"],
                             "recall_Dropout": df["recall_Dropout"].mean(), "precision_Dropout": df["precision_Dropout"].mean(),
                             "recall_Enrolled": df["recall_Enrolled"].mean(), "recall_Graduate": df["recall_Graduate"].mean(),
                             "accuracy": df["valid_accuracy"].mean()})
            # rule 5: the best mean wins only if its gain over "none" is bigger than the paired std
            if variant != "none" and p["mean_diff"] > p["std_diff"] and (best_gain is None or p["mean_diff"] > best_gain):
                best_variant, best_gain = variant, p["mean_diff"]
        final[family] = {"variant": best_variant, "config": variant_cfg[(family, best_variant)]}
    imb = pd.DataFrame(imb_rows)
    imb["chosen"] = [final[k]["variant"] == v for k, v in
                     zip([{v: k for k, v in NAMES.items()}[m] for m in imb["model"]], imb["variant"])]
    imb.to_csv(out / "imbalance.csv", index=False)
    with open(out / "imbalance.md", "w") as f:
        f.write(f"Imbalance fixes, mean over {len(seeds)} protected split seeds (validation). Each variant re-tuned "
                "on seed 42. Rule 5: keep a fix only if its mean gain beats the std of the paired gains.\n\n"
                + md_table(imb.drop(columns=["config"]), 3))
    final["cutoff"] = {"variant": "none", "config": chosen_cfg["cutoff"]}
    print("final variants:", {k: v["variant"] for k, v in final.items()})
    tick("imbalance", t0)

    # -----------------------------------------------------------------------
    # 4. main comparison: seed 42 + 10 protected seeds, bootstrap CIs, paired comparison
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    fitted, preds, probas, fit_secs, train_f1 = {}, {}, {}, {}, {}
    for family in ["cutoff"] + LEARNED:
        X_tr, t_tr = part(s, family, "train")
        X_va, _ = part(s, family, "valid")
        model, n, sec = fit_model(family, final[family]["config"], final[family]["variant"], X_tr, t_tr, RANDOM_STATE)
        fitted[family], fit_secs[family] = model, sec
        preds[family] = np.asarray(model.predict(X_va))
        train_f1[family] = evaluate(t_tr, model.predict(X_tr))["macro_f1"]
        if hasattr(model, "predict_proba"):
            probas[family] = np.asarray(model.predict_proba(X_va))
    for name, strategy in [("majority", "most_frequent"), ("stratified", "stratified")]:
        dummy = DummyClassifier(strategy=strategy, random_state=RANDOM_STATE).fit(s["X_train"], s["t_train"])
        preds[name] = dummy.predict(s["X_valid"])
        train_f1[name] = evaluate(s["t_train"], dummy.predict(s["X_train"]))["macro_f1"]
        fit_secs[name] = np.nan

    seed_frames = []
    for seed in seeds:
        ss = splits[seed]
        for name, strategy in [("majority", "most_frequent"), ("stratified", "stratified")]:
            dummy = DummyClassifier(strategy=strategy, random_state=seed).fit(ss["X_train"], ss["t_train"])
            seed_frames.append(pd.DataFrame([scores_row("final seeds", name, "none", {}, seed, len(ss["t_train"]),
                                                        np.nan, ss["t_valid"], dummy.predict(ss["X_valid"]))]))
    seed_frames.append(seed_runs("cutoff", final["cutoff"]["config"], "none", seeds, splits, "final seeds"))
    for family in LEARNED:
        seed_frames.append(variant_seeds[(family, final[family]["variant"])])
    seed_df = pd.concat(seed_frames, ignore_index=True)
    seed_df = seed_df[["model", "variant", "config", "split_seed", "n_train", "train_macro_f1", "valid_macro_f1",
                       "valid_accuracy"] + [f"{m}_{c}" for c in CLASS_ORDER for m in ["precision", "recall", "f1"]]]
    seed_df.to_csv(out / "seed_runs.csv", index=False)
    per_seed = seed_df.pivot(index="split_seed", columns="model", values="valid_macro_f1")

    order = ["majority", "stratified", "cutoff"] + LEARNED
    main_rows = []
    for name in order:
        va = evaluate(t_va, preds[name])
        lo, hi = bootstrap_ci(t_va, preds[name], n_boot=n_boot)
        r = {"model": NAMES[name], "variant": final.get(name, {}).get("variant", "-"),
             "config": json.dumps(final[name]["config"]) if name in final else "-",
             "train_macro_f1": train_f1[name], "valid_macro_f1": va["macro_f1"],
             "valid_macro_f1_ci_low": lo, "valid_macro_f1_ci_high": hi,
             "seed_mean": per_seed[name].mean(), "seed_std": per_seed[name].std(),
             "valid_accuracy": va["accuracy"]}
        for c in CLASS_ORDER:
            r[f"precision_{c}"], r[f"recall_{c}"], r[f"f1_{c}"] = va[f"precision_{c}"], va[f"recall_{c}"], va[f"f1_{c}"]
        r["dropout_flags"] = int((preds[name] == 0).sum())
        r["fit_seconds"] = fit_secs[name]
        main_rows.append(r)
    main_df = pd.DataFrame(main_rows)

    # rule 6: highest seed mean; a simpler family within one paired std is preferred
    top = max(SIMPLICITY, key=lambda f: per_seed[f].mean())
    chosen_system = top
    for f in SIMPLICITY[:SIMPLICITY.index(top)]:
        p = paired(per_seed[top], per_seed[f])
        if p["mean_diff"] <= p["std_diff"]:
            chosen_system = f
            break
    main_df["chosen_system"] = [n == NAMES[chosen_system] for n in main_df["model"]]
    main_df.to_csv(out / "main_results.csv", index=False)
    cols = ["model", "variant", "train_macro_f1", "valid_macro_f1", "valid_macro_f1_ci_low", "valid_macro_f1_ci_high",
            "seed_mean", "seed_std", "valid_accuracy", "precision_Dropout", "recall_Dropout", "recall_Enrolled",
            "recall_Graduate", "fit_seconds"]
    with open(out / "main_results.md", "w") as f:
        f.write(f"Validation, official split (seed 42) with a {n_boot}-resample bootstrap 95% CI; mean/std over "
                f"{len(seeds)} protected split seeds (official test rows excluded). Test set not used. "
                f"Chosen system (rule 6): {NAMES[chosen_system]}.\n\n" + md_table(main_df[cols], 3))
    print(main_df[cols].round(3).to_string(index=False))

    pair_rows = []
    fams = ["cutoff"] + LEARNED
    for i, a in enumerate(fams):
        for b in fams[i + 1:] + (["stratified"] if a == fams[0] else []):
            p = paired(per_seed[a], per_seed[b])
            lo, hi = bootstrap_ci(t_va, preds[a], y2=preds[b], n_boot=n_boot)
            pair_rows.append({"model_a": NAMES[a], "model_b": NAMES[b], "a_wins": p["a_wins"], "n_seeds": p["n_seeds"],
                              "seed_mean_diff": p["mean_diff"], "seed_std_diff": p["std_diff"],
                              "valid_diff_seed42": macro_f1_fast(t_va, preds[a]) - macro_f1_fast(t_va, preds[b]),
                              "valid_diff_ci_low": lo, "valid_diff_ci_high": hi})
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(out / "paired_comparison.csv", index=False)
    with open(out / "paired_comparison.md", "w") as f:
        f.write("Paired comparison. Wins and mean/std of the difference over the protected split seeds; the CI is a "
                "paired bootstrap on the seed-42 validation set. The seed splits overlap (they share most training "
                "rows), so a t-test over seeds would be overconfident and isn't reported.\n\n" + md_table(pairs, 3))

    # main figure: every seed's score, the seed mean, and the seed-42 bootstrap CI
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, name in enumerate(order):
        vals = per_seed[name]
        ax.scatter(vals, np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals)), s=14, alpha=0.6,
                   color="#7f7f7f" if name in ("majority", "stratified", "cutoff") else "#2a78d6")
        r = main_df.iloc[i]
        ax.errorbar(r["valid_macro_f1"], i + 0.3, xerr=[[r["valid_macro_f1"] - r["valid_macro_f1_ci_low"]],
                                                        [r["valid_macro_f1_ci_high"] - r["valid_macro_f1"]]],
                    fmt="D", color="black", ms=4, capsize=3)
        ax.plot([vals.mean()] * 2, [i - 0.2, i + 0.2], color="#eb6834", lw=2)
    ax.axvline(M2_SUCCESS_BAR, color="grey", ls="--", lw=1)
    ax.text(M2_SUCCESS_BAR + 0.005, len(order) - 0.6, "M2 bar 0.272", fontsize=8, color="grey")
    ax.set_yticks(range(len(order)), [NAMES[n] + (" *" if n == chosen_system else "") for n in order])
    ax.set_xlabel("Validation macro-F1")
    ax.set_title(f"Dots: {len(seeds)} protected splits; orange: seed mean; black: seed-42 score with 95% bootstrap CI")
    ax.title.set_fontsize(9)
    plt.tight_layout(); plt.savefig(out / "main_results.png", dpi=150); plt.close()
    tick("main comparison", t0)

    # -----------------------------------------------------------------------
    # 5. error analysis on the official validation set
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    raw = clean(load_raw())
    valid_idx = s["X_valid"].index
    raw_valid = raw.loc[valid_idx]
    X_raw_valid = s["X"].loc[valid_idx]

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.2))
    for ax, name in zip(axes, ["cutoff"] + LEARNED):
        plot_confusion(t_va, preds[name], NAMES[name], ax=ax)
    plt.tight_layout(); plt.savefig(out / "confusion_m5.png", dpi=130); plt.close()

    br = []
    for name in ["cutoff"] + LEARNED:
        y = preds[name]
        for ti, tn in enumerate(CLASS_ORDER):
            for yi, yn in enumerate(CLASS_ORDER):
                if ti != yi:
                    br.append({"model": NAMES[name], "true": tn, "predicted": yn, "count": int(((t_va == ti) & (y == yi)).sum()),
                               "share_of_true_class": float(((t_va == ti) & (y == yi)).sum() / (t_va == ti).sum())})
    pd.DataFrame(br).to_csv(out / "error_breakdown.csv", index=False)

    # error rate by share of first-semester units passed (the cutoff rule's input)
    share = CutoffRule.passed_share(X_raw_valid)
    bins = np.select([np.isnan(share), share == 0, share < 0.5, share < 1], ["no units recorded", "0 passed",
                                                                              "under half", "half or more"], "all passed")
    unit_rows = []
    for b in ["no units recorded", "0 passed", "under half", "half or more", "all passed"]:
        m = bins == b
        for name in [chosen_system, "softmax", "forest"] if chosen_system not in ("softmax", "forest") else ["softmax", "forest"]:
            y = preds[name][m]
            unit_rows.append({"units_passed": b, "model": NAMES[name], "n": int(m.sum()),
                              "share_Dropout": float(np.mean(t_va[m] == 0)), "share_Enrolled": float(np.mean(t_va[m] == 1)),
                              "share_Graduate": float(np.mean(t_va[m] == 2)), "accuracy": float(np.mean(y == t_va[m])),
                              "macro_f1": evaluate(t_va[m], y)["macro_f1"],
                              "n_Enrolled": int((t_va[m] == 1).sum()), "Enrolled_caught": int(((t_va[m] == 1) & (y == 1)).sum())})
    pd.DataFrame(unit_rows).to_csv(out / "error_by_units.csv", index=False)

    # most confident mistakes of the probabilistic chosen model (Lab 6 Part 5: look at the errors)
    err_model = chosen_system if chosen_system in probas else "softmax"
    P = probas[err_model]
    yhat = preds[err_model]
    conf = P.max(axis=1)
    wrong = np.where(yhat != t_va)[0]
    top_wrong = wrong[np.argsort(-conf[wrong])][:8]
    cw = raw_valid.iloc[top_wrong][SHOW_COLS + ["Target"]].copy()
    cw["Predicted"] = [CLASS_ORDER[i] for i in yhat[top_wrong]]
    cw["confidence"] = conf[top_wrong]
    cw["model"] = NAMES[err_model]
    cw.to_csv(out / "confident_errors.csv", index_label="row_id")

    # where softmax and the forest disagree
    a, b = preds["softmax"], preds["forest"]
    dis = a != b
    pd.DataFrame([{"n_valid": len(t_va), "disagree": int(dis.sum()),
                   "softmax_right": int((dis & (a == t_va)).sum()), "forest_right": int((dis & (b == t_va)).sum()),
                   "both_wrong": int((dis & (a != t_va) & (b != t_va)).sum()),
                   "agree_and_wrong": int((~dis & (a != t_va)).sum())}]).to_csv(out / "error_disagreement.csv", index=False)

    # examples (failures and successes) from the chosen system, labelled with the right model this time
    yc = preds[chosen_system]
    cases = [("missed Enrolled", np.where((t_va == 1) & (yc != 1))[0][:4]),
             ("missed Dropout (called Graduate)", np.where((t_va == 0) & (yc == 2))[0][:2]),
             ("caught Dropout", np.where((t_va == 0) & (yc == 0))[0][:2])]
    pick = [i for _, idx in cases for i in idx]
    ex = raw_valid.iloc[pick][SHOW_COLS + ["Target"]].copy()
    ex["Predicted"] = [CLASS_ORDER[i] for i in yc[pick]]
    ex["case"] = [label for label, idx in cases for _ in idx]
    ex["model"] = NAMES[chosen_system]
    ex.to_csv(out / "error_examples.csv", index_label="row_id")

    # Dropout one-vs-rest precision-recall and ROC curves (Lab 6)
    curve_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name in LEARNED:
        score = probas[name][:, 0]
        pr, rc, _ = precision_recall_curve(t_va == 0, score)
        fpr, tpr, _ = roc_curve(t_va == 0, score)
        ap, auc_ = average_precision_score(t_va == 0, score), roc_auc_score(t_va == 0, score)
        curve_rows.append({"model": NAMES[name], "dropout_average_precision": ap, "dropout_roc_auc": auc_})
        axes[0].plot(rc, pr, label=f"{NAMES[name]} (AP {ap:.2f})")
        axes[1].plot(fpr, tpr, label=f"{NAMES[name]} (AUC {auc_:.2f})")
    base_rate = np.mean(t_va == 0)
    axes[0].axhline(base_rate, color="grey", ls="--", lw=1, label=f"base rate {base_rate:.2f}")
    axes[1].plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
    axes[0].set(xlabel="Dropout recall", ylabel="Dropout precision", title="Precision-recall, Dropout vs rest")
    axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC, Dropout vs rest")
    axes[0].legend(fontsize=8); axes[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(out / "pr_roc_dropout.png", dpi=150); plt.close()
    pd.DataFrame(curve_rows).to_csv(out / "dropout_curves.csv", index=False)
    tick("error analysis", t0)

    # -----------------------------------------------------------------------
    # 6. sensitivity, robustness, ablation
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    abl_models = ["softmax", "forest"] + ([chosen_system] if chosen_system not in ("softmax", "forest", "cutoff") else [])
    abl_rows = []
    splits2 = {seed: load_protected_splits(seed, keep_second_sem=True) for seed in seeds}
    for family in abl_models:
        cfg, variant = final[family]["config"], final[family]["variant"]
        full = variant_seeds[(family, variant)].set_index("split_seed")["valid_macro_f1"]
        settings = [("all features (final model)", None, splits), ("enrollment-time only (no 1st-semester data)", "first_semester", splits),
                    ("without financial (tuition, debtor, scholarship)", "financial", splits),
                    ("without macro/cohort (GDP, unemployment, inflation)", "macro_cohort", splits),
                    ("without demographic / family background", "demographic", splits),
                    ("with 2nd-semester data (after the prediction point; reference only)", None, splits2)]
        for label, group, sp in settings:
            if group is None and sp is splits:
                df = variant_seeds[(family, variant)]
            else:
                df = seed_runs(family, cfg, variant, seeds, sp, f"ablation: {label}", drop_group=group)
            vals = df.set_index("split_seed")["valid_macro_f1"]
            p = paired(vals, full)
            abl_rows.append({"model": NAMES[family], "setting": label, "n_features": int(drop_feature_group(s["X_train"], group).shape[1]) if group else (int(splits2[seeds[0]]["X_train"].shape[1]) if sp is splits2 else int(s["X_train"].shape[1])),
                             "valid_macro_f1_mean": vals.mean(), "valid_macro_f1_std": vals.std(),
                             "diff_vs_full_mean": p["mean_diff"], "diff_vs_full_std": p["std_diff"], "wins_vs_full": p["a_wins"],
                             "recall_Dropout": df["recall_Dropout"].mean(), "precision_Dropout": df["precision_Dropout"].mean(),
                             "recall_Enrolled": df["recall_Enrolled"].mean()})
    abl = pd.DataFrame(abl_rows)
    abl.to_csv(out / "ablation.csv", index=False)
    with open(out / "ablation.md", "w") as f:
        f.write(f"Feature-group ablation, final configs refit without re-tuning, mean over {len(seeds)} protected seeds "
                "(validation). diff = setting minus all features, paired by seed.\n\n" + md_table(abl, 3))
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = abl["setting"].unique()
    for j, family in enumerate(abl_models):
        sub = abl[abl["model"] == NAMES[family]].set_index("setting").loc[labels]
        y = np.arange(len(labels)) + (j - (len(abl_models) - 1) / 2) * 0.35
        ax.barh(y, sub["valid_macro_f1_mean"], xerr=sub["valid_macro_f1_std"], height=0.35, label=NAMES[family], capsize=2)
    ax.set_yticks(range(len(labels)), labels, fontsize=8); ax.invert_yaxis()
    ax.set_xlim(0.3, 0.8); ax.set_xlabel("Validation macro-F1 (mean ± std over seeds)"); ax.legend(fontsize=8)
    ax.set_title("Feature-group ablation")
    plt.tight_layout(); plt.savefig(out / "ablation.png", dpi=150); plt.close()
    tick("ablation", t0)

    # leave-one-cohort-out on the development rows only (the official test rows stay out)
    t0 = time.perf_counter()
    X_dev_raw = s["X"].loc[s["X_train"].index.append(s["X_valid"].index)]
    t_dev = s["t"].loc[X_dev_raw.index]
    cohort = cohort_ids(s["X"]).loc[X_dev_raw.index]
    loco_rows = []
    for c in sorted(cohort.unique()):
        tr_idx, te_idx = X_dev_raw.index[cohort != c], X_dev_raw.index[cohort == c]
        Xtr, Xte, _ = normalize(X_dev_raw.loc[tr_idx], X_dev_raw.loc[te_idx], X_dev_raw.loc[te_idx], continuous_cols)
        for family in ["softmax", "forest"]:
            model, n, _ = fit_model(family, final[family]["config"], final[family]["variant"], Xtr, t_dev.loc[tr_idx], RANDOM_STATE)
            y = model.predict(Xte)
            r = scores_row("leave-one-cohort-out", family, final[family]["variant"], final[family]["config"], int(c), n,
                           np.nan, t_dev.loc[te_idx], y)
            g = X_dev_raw.loc[te_idx].iloc[0]
            loco_rows.append({"cohort": int(c), "GDP": g["GDP"], "unemployment": g["Unemployment rate"],
                              "inflation": g["Inflation rate"], "n_heldout": len(te_idx),
                              "share_Dropout": float(np.mean(t_dev.loc[te_idx] == 0)),
                              "model": NAMES[family], "heldout_macro_f1": r["valid_macro_f1"],
                              "recall_Dropout": r["recall_Dropout"], "recall_Enrolled": r["recall_Enrolled"]})
    loco = pd.DataFrame(loco_rows)
    loco.to_csv(out / "leave_one_cohort_out.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for family in ["softmax", "forest"]:
        sub = loco[loco["model"] == NAMES[family]]
        ax.plot(sub["cohort"], sub["heldout_macro_f1"], marker="o", label=f"{NAMES[family]} (held-out cohort)")
        ax.axhline(per_seed[family].mean(), ls="--", lw=1, color=ax.lines[-1].get_color(), label=f"{NAMES[family]} random-split mean")
    ax.set_xlabel("Held-out cohort (ordered by GDP)"); ax.set_ylabel("Macro-F1"); ax.legend(fontsize=7)
    ax.set_title("Leave-one-cohort-out (development rows only)")
    plt.tight_layout(); plt.savefig(out / "leave_one_cohort_out.png", dpi=150); plt.close()
    tick("leave-one-cohort-out", t0)

    # kNN sparsity hypothesis (M4): drop the 147 one-hot columns
    t0 = time.perf_counter()
    knn_rows = []
    kc, kv = final["knn"]["config"], final["knn"]["variant"]
    knn_full = variant_seeds[("knn", kv)].set_index("split_seed")["valid_macro_f1"]
    no_oh = seed_runs("knn", kc, kv, seeds, splits, "kNN without one-hot (same k)", drop_group="one_hot")
    s_no = dict(s, X_train=drop_feature_group(s["X_train"], "one_hot"), X_valid=drop_feature_group(s["X_valid"], "one_hot"))
    retune = grid_search("knn", spaces["knn"], s_no, experiment="kNN without one-hot: re-tune")
    rbest = max(retune, key=lambda r: r["valid_macro_f1"])["config"]
    no_oh_rt = seed_runs("knn", rbest, kv, seeds, splits, "kNN without one-hot (re-tuned k)", drop_group="one_hot")
    for label, cfg, df in [("all 169 features", kc, variant_seeds[("knn", kv)]), ("no one-hot columns, same k", kc, no_oh),
                           ("no one-hot columns, k re-tuned", rbest, no_oh_rt)]:
        vals = df.set_index("split_seed")["valid_macro_f1"]
        p = paired(vals, knn_full)
        knn_rows.append({"setting": label, "config": json.dumps(cfg), "valid_macro_f1_mean": vals.mean(),
                         "valid_macro_f1_std": vals.std(), "diff_vs_all_mean": p["mean_diff"],
                         "wins_vs_all": p["a_wins"], "gap_to_tree_mean": vals.mean() - per_seed["tree"].mean()})
    pd.DataFrame(knn_rows).to_csv(out / "knn_sparsity.csv", index=False)

    # hyperparameter sensitivity curves from the tuning grids
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    g = pd.read_csv(out / "grid_softmax.csv")
    g = g[g["alpha"] == final["softmax"]["config"]["alpha"]]
    for lam, sub in g.groupby("lam"):
        axes[0, 0].plot(sub["n_iters"], sub["valid_macro_f1"], marker="o", label=f"λ = {lam:g}")
    axes[0, 0].set(xscale="log", xlabel="gradient-descent steps", ylabel="valid macro-F1",
                   title=f"Softmax (α = {final['softmax']['config']['alpha']})"); axes[0, 0].legend(fontsize=7)
    g = pd.read_csv(out / "grid_knn.csv")
    for m, sub in g.groupby("metric"):
        axes[0, 1].plot(sub["k"], sub["valid_macro_f1"], label=f"{m} (valid)")
    axes[0, 1].set(xlabel="k", ylabel="valid macro-F1", title="kNN"); axes[0, 1].legend(fontsize=7)
    g = pd.read_csv(out / "grid_tree.csv")
    tc = final["tree"]["config"]
    sub = g[(g["criterion"] == tc["criterion"]) & (g["min_samples_split"] == tc["min_samples_split"])]
    axes[1, 0].plot(sub["max_depth"], sub["train_macro_f1"], marker="o", label="train")
    axes[1, 0].plot(sub["max_depth"], sub["valid_macro_f1"], marker="o", label="valid")
    axes[1, 0].set(xlabel="max_depth", ylabel="macro-F1",
                   title=f"Decision tree ({tc['criterion']}, min_samples_split = {tc['min_samples_split']})"); axes[1, 0].legend(fontsize=7)
    g = pd.read_csv(out / "grid_forest.csv")
    fc = final["forest"]["config"]
    g["max_features"] = g["max_features"].fillna("None").astype(str)
    g["max_depth_s"] = g["max_depth"].fillna(-1)
    sub = g[(g["max_depth_s"] == (fc["max_depth"] if fc["max_depth"] is not None else -1)) & (g["min_samples_leaf"] == fc["min_samples_leaf"])]
    for mf, ss_ in sub.groupby("max_features"):
        axes[1, 1].plot(ss_["n_estimators"], ss_["valid_macro_f1"], marker="o", label=f"max_features = {mf}")
    axes[1, 1].set(xlabel="number of trees", ylabel="valid macro-F1",
                   title=f"Random forest (max_depth = {fc['max_depth']}, min_samples_leaf = {fc['min_samples_leaf']})")
    axes[1, 1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(out / "sensitivity.png", dpi=150); plt.close()

    # learning curve (Lab 9: more data mostly lowers variance) on seeds 0-4
    lc_rows = []
    lc_seeds = seeds[:5]
    for frac in [0.25, 0.5, 0.75, 1.0]:
        for seed in lc_seeds:
            ss = splits[seed]
            if frac < 1:
                idx, _ = train_test_split(ss["X_train"].index, train_size=frac, stratify=ss["t_train"], random_state=seed)
            else:
                idx = ss["X_train"].index
            for family in ["softmax", "tree", "forest"]:
                model, n, _ = fit_model(family, final[family]["config"], final[family]["variant"],
                                        ss["X_train"].loc[idx], ss["t_train"].loc[idx], seed)
                lc_rows.append({"model": NAMES[family], "train_fraction": frac, "n_train": len(idx), "split_seed": seed,
                                "train_macro_f1": evaluate(ss["t_train"].loc[idx], model.predict(ss["X_train"].loc[idx]))["macro_f1"],
                                "valid_macro_f1": evaluate(ss["t_valid"], model.predict(ss["X_valid"]))["macro_f1"]})
    lc = pd.DataFrame(lc_rows)
    lc.to_csv(out / "learning_curve.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, sub in lc.groupby("model"):
        m = sub.groupby("n_train")[["train_macro_f1", "valid_macro_f1"]].mean()
        sd = sub.groupby("n_train")["valid_macro_f1"].std()
        line = ax.errorbar(m.index, m["valid_macro_f1"], yerr=sd, marker="o", capsize=3, label=f"{name} valid")
        ax.plot(m.index, m["train_macro_f1"], ls=":", color=line[0].get_color(), label=f"{name} train")
    ax.set(xlabel="training students", ylabel="macro-F1", title=f"Learning curves (mean ± std over seeds {lc_seeds[0]}-{lc_seeds[-1]})")
    ax.legend(fontsize=7, ncol=2)
    plt.tight_layout(); plt.savefig(out / "learning_curve.png", dpi=150); plt.close()

    # Lab 9 estimate_variance, adapted to 3 classes: refit on random 1,500-student subsets of the
    # official training set and measure how often the validation predictions change
    rng = np.random.default_rng(RANDOM_STATE)
    var_rows = []
    for family in ["softmax", "tree", "forest"]:
        ys, f1s = [], []
        for _ in range(4 if args.quick else 10):
            sub_idx = rng.choice(len(s["X_train"]), size=1500, replace=False)
            model, _, _ = fit_model(family, final[family]["config"], final[family]["variant"],
                                    s["X_train"].iloc[sub_idx], s["t_train"].iloc[sub_idx], RANDOM_STATE)
            y = np.asarray(model.predict(s["X_valid"]))
            ys.append(y); f1s.append(evaluate(t_va, y)["macro_f1"])
        ys = np.stack(ys)
        modal_share = np.array([np.bincount(ys[:, j], minlength=3).max() for j in range(ys.shape[1])]) / ys.shape[0]
        var_rows.append({"model": NAMES[family], "tries": ys.shape[0], "subset_size": 1500,
                         "prediction_instability": float(np.mean(1 - modal_share)),
                         "share_students_with_any_change": float(np.mean(modal_share < 1)),
                         "valid_macro_f1_mean": float(np.mean(f1s)), "valid_macro_f1_std": float(np.std(f1s))})
    pd.DataFrame(var_rows).to_csv(out / "variance_lab9.csv", index=False)
    tick("sensitivity", t0)

    # -----------------------------------------------------------------------
    # 7. subgroups (validation) with bootstrap CIs, and the Lab 6 per-group threshold
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    attrs = subgroup_attributes(X_raw_valid)
    sub_models = ["softmax", "forest"] + ([chosen_system] if chosen_system not in ("softmax", "forest") else [])
    sub_rows = []
    for attr, groups in attrs.items():
        for grp in sorted(set(groups)):
            m = groups == grp
            for name in sub_models:
                y, tt = preds[name][m], t_va[m]
                f1_lo, f1_hi = bootstrap_ci(tt, y, n_boot=n_boot)
                r_lo, r_hi = bootstrap_ci(tt, y, stat=recall_dropout, n_boot=n_boot)
                p_lo, p_hi = bootstrap_ci(tt, y, stat=precision_dropout, n_boot=n_boot)
                sub_rows.append({"attribute": attr, "group": grp, "n": int(m.sum()), "n_Dropout": int((tt == 0).sum()),
                                 "dropout_rate": float(np.mean(tt == 0)), "model": NAMES[name],
                                 "macro_f1": macro_f1_fast(tt, y), "macro_f1_ci_low": f1_lo, "macro_f1_ci_high": f1_hi,
                                 "recall_Dropout": recall_dropout(tt, y), "recall_Dropout_ci_low": r_lo, "recall_Dropout_ci_high": r_hi,
                                 "precision_Dropout": precision_dropout(tt, y), "precision_Dropout_ci_low": p_lo,
                                 "precision_Dropout_ci_high": p_hi, "recall_Enrolled": evaluate(tt, y)["recall_Enrolled"]})
    subg = pd.DataFrame(sub_rows)
    subg.to_csv(out / "subgroups.csv", index=False)

    # Lab 6: the threshold on P(Dropout) that catches 80% of each group's Dropouts, and the
    # false-positive rate that costs
    thr_model = chosen_system if chosen_system in probas else "softmax"
    pdrop = probas[thr_model][:, 0]
    thr_rows = []
    for attr in ["Gender", "Scholarship holder", "Tuition fees up to date", "Mother's education", "Age at enrollment"]:
        groups = attrs[attr]
        for grp in ["all students"] + sorted(set(groups)):
            m = np.ones(len(t_va), bool) if grp == "all students" else groups == grp
            if (t_va[m] == 0).sum() < 5 or (t_va[m] != 0).sum() < 5:
                continue
            fpr, tpr, thr = roc_curve(t_va[m] == 0, pdrop[m])
            j = int(np.argmin(np.abs(tpr - 0.8)))
            thr_rows.append({"attribute": attr, "group": grp, "model": NAMES[thr_model], "n": int(m.sum()),
                             "n_Dropout": int((t_va[m] == 0).sum()), "threshold_for_80pct_recall": float(min(thr[j], 1.0)),
                             "tpr": float(tpr[j]), "fpr": float(fpr[j])})
    pd.DataFrame(thr_rows).to_csv(out / "subgroup_thresholds.csv", index=False)
    tick("subgroups", t0)

    # -----------------------------------------------------------------------
    # 8. lock the configuration, save chosen settings and logs
    # -----------------------------------------------------------------------
    locked = {
        "written": datetime.now().isoformat(timespec="seconds"),
        "note": "Written by python -m src.final_experiments before the test set was scored. "
                "src/test_final.py fits exactly these configs on the official training split.",
        "split": "official seed-42 split: 3,096 train / 664 valid / 664 test",
        "chosen_system": chosen_system,
        "final_models": {f: {"name": NAMES[f], "variant": final[f]["variant"], "config": final[f]["config"]}
                         for f in ["cutoff"] + LEARNED},
        "seed_mean_valid_macro_f1": {f: float(per_seed[f].mean()) for f in ["majority", "stratified", "cutoff"] + LEARNED},
        "python": platform.python_version(), "numpy": np.__version__, "scikit-learn": sklearn.__version__,
        "quick": args.quick,
    }
    # M6: a rerun (bash reproduce.sh) must not move the lock time, because it is the evidence that
    # the configs were fixed before src/test_final.py scored the test set. If the configs come out
    # the same, keep the original "written" time and record the rerun separately.
    locked_path = out / "locked_config.json"
    if locked_path.exists():
        with open(locked_path) as f:
            previous = json.load(f)
        same = json.loads(json.dumps(locked["final_models"], default=str)) == previous.get("final_models")
        if same and previous.get("quick") == locked["quick"]:
            locked["last_reproduced"] = locked["written"]
            locked["written"] = previous["written"]
        else:
            print("WARNING: the final configs differ from the existing locked_config.json. The test set was "
                  "scored with the old ones, so report this.")
    with open(locked_path, "w") as f:
        json.dump(locked, f, indent=2, default=str)

    pd.DataFrame(RUN_LOG).to_csv(out / "run_log.csv", index=False)
    log_path = out / "experiment_log.csv"
    new_log = not log_path.exists()
    with open(log_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_log:
            w.writerow(["timestamp", "command", "python", "sklearn", "test_used", "n_fits", "chosen_system"]
                       + [f"{f}_config" for f in ["cutoff"] + LEARNED]
                       + [f"{f}_seed_mean" for f in ["cutoff"] + LEARNED] + ["seconds"])
        w.writerow([datetime.now().isoformat(timespec="seconds"),
                    "python -m src.final_experiments" + (" --quick" if args.quick else ""),
                    platform.python_version(), sklearn.__version__, 0, len(RUN_LOG), chosen_system]
                   + [json.dumps({"variant": final[f]["variant"], **final[f]["config"]}) for f in ["cutoff"] + LEARNED]
                   + [round(per_seed[f].mean(), 4) for f in ["cutoff"] + LEARNED]
                   + [round(time.perf_counter() - start, 1)])
    with open(out / "timings.json", "w") as f:
        json.dump(timings, f, indent=2)
    print(f"Done in {time.perf_counter() - start:.0f} s. Results in {out.relative_to(REPO_ROOT)}/")


if __name__ == "__main__":
    main()
