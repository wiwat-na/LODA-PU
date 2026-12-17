"""Leakage audit (review P0-01): every training input must be computable from data available at the cut-off T,
and slot features for slot k must use transactions up to the end of slot k only.
Run: python -m pytest -q tests/   (or python tests/test_leakage.py)"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import features as FE
import lodapu as LP

DAY, SLOT = FE.DAY, FE.SLOT


def synth(n=60, m=3000, T_end=10 * DAY, seed=0):
    r = np.random.default_rng(seed)
    s, d = r.integers(0, n, m), r.integers(0, n, m)
    tx = pd.DataFrame({"t": np.sort(r.integers(0, T_end, m)).astype(np.int64), "s": s.astype(np.int32), "d": d.astype(np.int32),
                       "usd": r.lognormal(5, 1, m).astype(np.float32), "fmt": pd.Categorical(r.choice(["ACH", "Wire", "Cash"], m)),
                       "cur": pd.Categorical(["X"] * m), "xbank": r.integers(0, 2, m).astype(np.int8),
                       "xcur": np.zeros(m, np.int8), "label": (r.random(m) < 0.05).astype(np.int8)})
    return tx, n


def test_window_features_ignore_other_windows():
    tx, n = synth()
    T = 5 * DAY
    a = FE.window_features(tx, n, 0, T)
    tx2 = tx.copy(); fut = tx2.t >= T
    tx2.loc[fut, "usd"] *= 7; tx2.loc[fut, "d"] = (tx2.loc[fut, "d"] + 1) % n      # rewrite the future
    b = FE.window_features(tx2, n, 0, T)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_window_features_do_not_use_labels_as_inputs():
    tx, n = synth()
    a = FE.window_features(tx, n, 0, 5 * DAY)
    tx2 = tx.copy(); tx2["label"] = 1 - tx2.label
    b = FE.window_features(tx2, n, 0, 5 * DAY)
    cols = [c for c in a.columns if c != "y_window"]
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True))


def test_slot_features_are_causal():
    """Features of (v, k) must not change when transactions after the end of slot k are altered."""
    tx, n = synth()
    FE.T_TRAIN = 5 * DAY
    a = FE.slot_features(tx, n).set_index(["v", "k"]).sort_index()
    for kcut in (3, 9, 15):
        tx2 = tx.copy(); fut = tx2.t >= (kcut + 1) * SLOT
        tx2.loc[fut, "usd"] *= 3; tx2.loc[fut, "s"] = (tx2.loc[fut, "s"] + 7) % n
        b = FE.slot_features(tx2, n).set_index(["v", "k"]).sort_index()
        ka = a[a.index.get_level_values("k") <= kcut]; kb = b[b.index.get_level_values("k") <= kcut]
        cols = [c for c in ka.columns if c != "k_rel"]
        pd.testing.assert_frame_equal(ka[cols], kb[cols], check_dtype=False)


def test_neighbour_label_features_use_only_labeled_after_onset():
    lv = pd.DataFrame({"v": [0, 0, 0, 1], "cp": [5, 5, 6, 5], "t": [100, 900, 900, 50]})
    lv["k"] = (lv.t // SLOT).astype(np.int16)
    slots = pd.DataFrame({"v": [0, 0, 1], "k": [0, 2, 0]})
    tau = np.full(10, -1); tau[5] = 500; tau[6] = 0
    cnt, cum = LP.neighbour_label_feats(lv, slots, np.array([5]), tau)     # 6 is not labeled
    assert list(cnt) == [0, 1, 0] and list(cum) == [0, 1, 0]


def test_delay_fit_uses_only_reports_before_cutoff():
    """Labeled delays are right-truncated at T - tau; the truncated fit must recover the true distribution
    while the naive fit is biased towards short delays."""
    r = np.random.default_rng(1); T = 10.0
    tau = r.uniform(0, T, 20000); d = r.lognormal(np.log(3) - 0.5, 1, 20000)
    obs = tau + d <= T
    Ft = LP.Delay.fit(d[obs], T - tau[obs], family="lognorm"); Fn = LP.Delay.fit(d[obs], T - tau[obs], family="lognorm", truncated=False)
    assert abs(Ft.median() - 3 * np.exp(-0.5)) < 0.25 < abs(Fn.median() - 3 * np.exp(-0.5))


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)


def test_elliptic_edges_within_time_step():
    """Degree and neighbourhood aggregates on Elliptic may not use later time steps: every edge must connect two
    transactions of the same time step. Skipped when the data set is not present (set ELLIPTIC_DIR)."""
    import pytest
    src = os.environ.get("ELLIPTIC_DIR", os.path.join(os.path.dirname(__file__), "..", "data", "elliptic_bitcoin_dataset"))
    if not os.path.exists(os.path.join(src, "elliptic_txs_edgelist.csv")):
        pytest.skip("Elliptic data not found")
    step = pd.read_csv(os.path.join(src, "elliptic_txs_features.csv"), header=None, usecols=[0, 1]).set_index(0)[1]
    e = pd.read_csv(os.path.join(src, "elliptic_txs_edgelist.csv"))
    assert (step.reindex(e.txId1).values == step.reindex(e.txId2).values).all()
