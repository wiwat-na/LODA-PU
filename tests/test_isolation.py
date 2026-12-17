"""Ground-truth isolation audit (review round 3, R03).

The simulators know quantities that a learner must never see: the true class of every training account (ytr), the
true onset of unlabeled mules (tau of hidden mules), the true delay distribution (Ftrue) and the true propensity
(eT_true, e_true_M), and the test labels (yte). This test scans the two experiment runners and classifies every
line that touches one of these names. A line is allowed only if it (a) simulates the label process, (b) computes an
evaluation metric or diagnostic after the learner has returned, (c) belongs to an oracle reference method, or (d) is
one of the documented exceptions listed below. Any unclassified use fails the test, so new code that routes ground
truth into a learner is caught. The classified uses are written to tests/provenance_log.txt.

Documented exception: nnPU, SIGN-nnPU and PU-GNN receive the true class prior float(ytr.mean()), as in their
original papers; this favours these baselines and is stated in the manuscript.
Run: python -m pytest -q tests/"""
import os, re

HERE = os.path.dirname(__file__); ROOT = os.path.join(HERE, "..")
TRUTH = re.compile(r"\b(ytr|yte|Ftrue|Ftrue_v|eT_true|e_true_M|eT_qtrue|hidden)\b")
RULES = [
    ("simulation", r"^\s*(vtr, ytr =|ytr, yte =|mu, Ftrue = true_delay|mu = np\.log\(mean\) - SIGMA \*\* 2 / 2; Ftrue = LP\.Delay|M = np\.flatnonzero\(ytr == 1\)|Ftrue_v = lambda|hidden = \(ytr == 1\) & \(s == 0\)|print\(\"train\")"),
    ("oracle reference", r"oracle|\"o\"|bag_w_o|ipw_o|eT_orc|eT_qtrue = |eT_true = |e_true_M = |eT_true\[M\] ="),
    ("metric / diagnostic", r"frac_hidden|e_mae|e_spearman|prior_true|prior_err|hidden_auprc|hidden_r1|hidden_prev|brier_hidden|ece_hidden|eT_mae_hidden|F_ks|F_naive_ks|F_true_median|test_auprc|test_auroc|test_r1|ece\(hidden"),
    ("documented exception: true prior for nnPU-type baselines", r"BL\.nnpu\(|PG\.pu_gnn\("),
]


def classify(line):
    for name, pat in RULES:
        if re.search(pat, line): return name
    return None


def audit(path):
    out, bad = [], []
    for i, line in enumerate(open(path), 1):
        code = line.split("#", 1)[0]
        if not TRUTH.search(code): continue
        k = classify(code)
        (out if k else bad).append(f"{os.path.basename(path)}:{i}: [{k or 'UNCLASSIFIED'}] {line.strip()[:140]}")
    return out, bad


def test_ground_truth_only_in_simulation_metrics_or_oracles():
    log, bad = [], []
    for f in ("run_hi_small.py", "run_elliptic.py"):
        o, b = audit(os.path.join(ROOT, f)); log += o; bad += b
    with open(os.path.join(HERE, "provenance_log.txt"), "w") as fh:
        fh.write("\n".join(log + bad) + "\n")
    assert not bad, "unclassified use of ground truth:\n" + "\n".join(bad)


def test_learners_take_no_ground_truth_arguments():
    """The learner functions receive features, the label vector s, propensities and folds only."""
    import inspect, sys
    sys.path.insert(0, ROOT)
    import lodapu as LP, baselines as BL
    for fn in (LP.sar_em, LP.dfm, LP.naive_oof, BL.bagging_pu):
        params = set(inspect.signature(fn).parameters)
        assert not params & {"y", "ytr", "y_true", "tau", "onset_true", "hidden"}, (fn.__name__, params)


def test_sar_em_is_reproducible_and_checkpoint_exact():
    """Same seed and inputs give identical output (common random numbers), and a checkpoint at iteration k of a
    longer run equals a run with n_iter = k (round 3, R04)."""
    import sys, numpy as np
    sys.path.insert(0, ROOT)
    import lodapu as LP
    r = np.random.default_rng(0); n = 3000
    X = r.normal(size=(n, 5)); y = (X[:, 0] + r.normal(size=n) > 1.5).astype(int)
    s = ((y == 1) & (r.random(n) < 0.4)).astype(int); eT = np.ones(n)
    g, fold, _ = LP.naive_oof(X, s, np.random.default_rng(1), 0)
    a = LP.sar_em(X, s, eT, g, fold, np.random.default_rng(5), 0, n_iter=2)
    b = LP.sar_em(X, s, eT, g, fold, np.random.default_rng(5), 0, n_iter=2)
    np.testing.assert_array_equal(a["w"], b["w"]); np.testing.assert_array_equal(a["model"].predict(X), b["model"].predict(X))
    t = LP.sar_em(X, s, eT, g, fold, np.random.default_rng(5), 0, n_iter=4, checkpoints=[2])
    np.testing.assert_array_equal(t["ck"][2]["w"], a["w"])
    np.testing.assert_allclose(t["ck"][2]["model"].predict(X), a["model"].predict(X))
