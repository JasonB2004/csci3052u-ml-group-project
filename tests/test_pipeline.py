"""
Sanity checks for the data pipeline and the softmax regression baseline.

    python -m tests.test_pipeline

Plain asserts, so no extra test package is needed. Every check prints a line when it passes.
"""
import numpy as np

from src.data import (DATA_PATH, DATA_SHA256, FEATURE_GROUPS, cohort_ids, continuous_cols, drop_feature_group,
                      file_sha256, group_columns, load_protected_splits, load_splits, undersample)
from src.evaluate import evaluate
from src.models import SoftmaxRegression, add_bias_column, one_hot, softmax


def test_dataset_version():
    assert file_sha256(DATA_PATH) == DATA_SHA256
    print("ok  dataset SHA-256 matches the M2 version")


def test_split_matches_m2():
    s = load_splits()
    assert s["X"].shape == (4424, 169)
    assert (len(s["X_train"]), len(s["X_valid"]), len(s["X_test"])) == (3096, 664, 664)
    assert set(s["X_train"].index).isdisjoint(s["X_valid"].index)
    assert set(s["X_train"].index).isdisjoint(s["X_test"].index)
    assert set(s["X_valid"].index).isdisjoint(s["X_test"].index)
    assert not any("2nd sem" in c for c in s["X_train"].columns)

    # class balance from the M2 split table (Dropout / Enrolled / Graduate)
    for ts in [s["t_train"], s["t_valid"], s["t_test"]]:
        p = ts.value_counts(normalize=True).sort_index().round(2).tolist()
        assert p == [0.32, 0.18, 0.5], p
    print("ok  design matrix 169 columns, split 3096/664/664, disjoint, stratified, no 2nd-sem columns")


def test_normalization_uses_training_stats():
    s = load_splits()
    train = s["X_train"][continuous_cols]
    assert np.allclose(train.mean(), 0, atol=1e-6)
    assert np.allclose(train.std(ddof=0), 1, atol=1e-3)   # slightly under 1 because of epsilon
    # one-hot / binary columns are untouched
    other = s["X_train"].drop(columns=continuous_cols)
    assert set(np.unique(other.to_numpy())) <= {0, 1}
    print("ok  continuous columns have train mean 0 / std 1, binary columns still 0/1")


def test_softmax_probabilities():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(5, 3)) * 50   # big logits would overflow without the max trick
    y = softmax(z)
    assert np.all(np.isfinite(y))
    assert np.allclose(y.sum(axis=1), 1)
    print("ok  softmax rows sum to 1 and stay finite for large logits")


def test_gradient_check():
    # compare the analytic gradient (1/N) X^T (Y - T) + lambda W (W5 p.96) with a
    # finite-difference estimate of dJ/dW on a small random problem
    rng = np.random.default_rng(1)
    X1 = add_bias_column(rng.normal(size=(20, 4)))
    T = one_hot(rng.integers(0, 3, size=20), 3)
    model = SoftmaxRegression(lam=0.1)
    model.W = rng.normal(size=(5, 3))

    analytic = model.gradient(X1, T)
    numeric = np.zeros_like(model.W)
    h = 1e-6
    for i in range(model.W.shape[0]):
        for k in range(model.W.shape[1]):
            W0 = model.W.copy()
            model.W[i, k] = W0[i, k] + h
            J_plus = model.cost(X1, T)
            model.W[i, k] = W0[i, k] - h
            J_minus = model.cost(X1, T)
            model.W = W0
            numeric[i, k] = (J_plus - J_minus) / (2 * h)
    assert np.max(np.abs(analytic - numeric)) < 1e-6, np.max(np.abs(analytic - numeric))
    print("ok  analytic gradient matches finite differences (max diff < 1e-6)")


def test_cost_decreases():
    s = load_splits()
    model = SoftmaxRegression(alpha=0.3, lam=0.01, n_iters=200).fit(s["X_train"], s["t_train"])
    J = np.array(model.cost_history)
    assert np.all(np.diff(J) <= 1e-12)   # W4 p.83: GD always decreases J for a small enough alpha
    print(f"ok  training cost decreases every step ({J[0]:.3f} -> {J[-1]:.3f})")


def test_deterministic():
    scores = []
    for _ in range(2):
        s = load_splits()
        model = SoftmaxRegression(alpha=0.3, lam=0.01, n_iters=200).fit(s["X_train"], s["t_train"])
        scores.append(evaluate(s["t_valid"], model.predict(s["X_valid"]))["macro_f1"])
    assert scores[0] == scores[1]
    print(f"ok  two runs give the same validation macro-F1 ({scores[0]:.4f})")


def test_undersample_train_only():
    # Lab 2 undersampling must only draw rows from the training split, and must leave
    # every class the size of the smallest one
    s = load_splits()
    X_bal, t_bal = undersample(s["X_train"], s["t_train"])
    assert set(X_bal.index) <= set(s["X_train"].index)
    assert set(X_bal.index).isdisjoint(s["X_valid"].index)
    assert set(X_bal.index).isdisjoint(s["X_test"].index)
    counts = t_bal.value_counts()
    assert counts.nunique() == 1 and counts.iloc[0] == s["t_train"].value_counts().min()
    assert (t_bal == s["t_train"].loc[X_bal.index]).all()   # labels stay attached to their rows
    print(f"ok  undersampling uses training rows only, {counts.iloc[0]} per class")


def test_protected_splits_keep_test_out():
    # M5: the official test rows must never appear in train/valid for any split seed,
    # and seed 42 must give back exactly the official split
    official = load_splits()
    test_rows = set(official["X_test"].index)
    p42 = load_protected_splits(42)
    assert list(p42["X_train"].index) == list(official["X_train"].index)
    assert list(p42["X_valid"].index) == list(official["X_valid"].index)
    assert np.allclose(p42["X_valid"].to_numpy(), official["X_valid"].to_numpy())
    for seed in range(10):
        p = load_protected_splits(seed)
        assert list(p["X_test"].index) == list(official["X_test"].index)
        assert test_rows.isdisjoint(p["X_train"].index) and test_rows.isdisjoint(p["X_valid"].index)
        assert (len(p["X_train"]), len(p["X_valid"])) == (3096, 664)
        assert p["t_valid"].value_counts(normalize=True).sort_index().round(2).tolist() == [0.32, 0.18, 0.5]
    print("ok  protected splits: official test rows never in train/valid for seeds 0-9, seed 42 = official")


def test_weighted_gradient_check():
    # same finite-difference check as above, for the class-weighted cost (M5)
    rng = np.random.default_rng(2)
    X1 = add_bias_column(rng.normal(size=(30, 4)))
    t = np.array([0] * 15 + [1] * 5 + [2] * 10)
    T = one_hot(t, 3)
    model = SoftmaxRegression(lam=0.1, class_weight="balanced")
    model.fit(X1[:, 1:], t)        # sets the per-example weights
    model.W = rng.normal(size=(5, 3))
    analytic = model.gradient(X1, T)
    numeric = np.zeros_like(model.W)
    h = 1e-6
    for i in range(model.W.shape[0]):
        for k in range(model.W.shape[1]):
            W0 = model.W.copy()
            model.W[i, k] = W0[i, k] + h
            J_plus = model.cost(X1, T)
            model.W[i, k] = W0[i, k] - h
            J_minus = model.cost(X1, T)
            model.W = W0
            numeric[i, k] = (J_plus - J_minus) / (2 * h)
    assert np.max(np.abs(analytic - numeric)) < 1e-6, np.max(np.abs(analytic - numeric))
    # balanced weights: every class has the same total weight
    totals = np.bincount(t, weights=model.sample_w)
    assert np.allclose(totals, totals[0])
    print("ok  class-weighted gradient matches finite differences, classes get equal total weight")


def test_unweighted_model_unchanged():
    # the M5 options must not change the M3/M4 model: class_weight=None and snapshots
    # give the same W, and a snapshot at the last step equals the final W
    s = load_splits()
    a = SoftmaxRegression(alpha=0.3, lam=0, n_iters=300).fit(s["X_train"], s["t_train"])
    b = SoftmaxRegression(alpha=0.3, lam=0, n_iters=300, class_weight=None,
                          snapshot_iters=(100, 300)).fit(s["X_train"], s["t_train"])
    assert np.array_equal(a.W, b.W) and np.array_equal(b.snapshots[300], b.W)
    c = SoftmaxRegression(alpha=0.3, lam=0, n_iters=100).fit(s["X_train"], s["t_train"])
    assert np.array_equal(b.snapshots[100], c.W)
    print("ok  class_weight=None and snapshots leave the M3 model unchanged")


def test_feature_groups():
    s = load_splits()
    X = s["X"]
    sizes = {g: len(group_columns(X.columns, g)) for g in FEATURE_GROUPS}
    assert sizes["first_semester"] == 7 and sizes["financial"] == 3 and sizes["macro_cohort"] == 3
    assert sizes["one_hot"] == 147
    # demographic: 5 plain columns (gender, age, displaced, international, special needs) +
    # marital status (6) + parents' qualification (29 + 34) and occupation (13 + 13) one-hots
    assert sizes["demographic"] == 5 + 6 + 29 + 34 + 13 + 13, sizes["demographic"]
    for g in FEATURE_GROUPS:
        assert drop_feature_group(X, g).shape[1] == X.shape[1] - sizes[g]
    assert not any(c.startswith("Course") for c in drop_feature_group(X, "one_hot").columns)
    cohorts = cohort_ids(X)
    assert cohorts.nunique() == 10 and cohorts.notna().all()
    print(f"ok  feature groups {sizes}, 10 cohorts")


def test_m6_followup_never_reads_test():
    # M6: raw_features() refuses the test part, and the parental-education groups built from the
    # validation rows match the M5 subgroup sizes (99 / 551 / 14 on the official split)
    from src.final_experiments import subgroup_attributes
    from src.m6_followup import ATTR, raw_features
    s = load_protected_splits(42)
    refused = False
    try:
        raw_features(s, "test")
    except ValueError:
        refused = True
    assert refused, "raw_features() must refuse the test part"
    X_raw = raw_features(s, "valid")
    assert not set(X_raw.index) & set(s["X_test"].index)
    g = subgroup_attributes(X_raw)[ATTR]
    counts = {str(k): int((g == k).sum()) for k in sorted(set(g))}
    assert counts == {"higher education": 99, "no higher education": 551, "unknown": 14}, counts
    print(f"ok  M6 follow-up reads train/valid only; mother's-education groups {counts}")


if __name__ == "__main__":
    test_dataset_version()
    test_split_matches_m2()
    test_normalization_uses_training_stats()
    test_softmax_probabilities()
    test_gradient_check()
    test_cost_decreases()
    test_deterministic()
    test_undersample_train_only()
    test_protected_splits_keep_test_out()
    test_weighted_gradient_check()
    test_unweighted_model_unchanged()
    test_feature_groups()
    test_m6_followup_never_reads_test()
    print("All checks passed.")
