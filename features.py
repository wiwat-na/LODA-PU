"""Step 2 (LODA-PU): account features per window and causal slot features for the onset model.
Usage: python features.py <datadir>
Writes win_train.parquet [0,5d), win_test.parquet [5d,10d), slots_train.parquet (one row per active
(account, 6-hour slot) of the training window, features use only tx up to the end of that slot)."""
import sys, numpy as np, pandas as pd, scipy.sparse as sp

D = sys.argv[1] if len(sys.argv) > 1 else None   # None when imported (tests, paysim_prepare)
DAY, SLOT = 1440, 360
T_TRAIN, T_END = 5 * DAY, 10 * DAY


def long_view(w):
    """Each tx twice: once from the sender's side (dir=0, out) and once from the receiver's (dir=1, in)."""
    o = pd.DataFrame({"v": w.s.values, "cp": w.d.values, "dir": 0})
    i = pd.DataFrame({"v": w.d.values, "cp": w.s.values, "dir": 1})
    common = {c: np.tile(w[c].values, 2) for c in ["t", "usd", "xbank", "xcur", "label"]}
    lv = pd.concat([o, i], ignore_index=True)
    for c, v in common.items(): lv[c] = v
    lv["fmt"] = pd.Categorical(np.tile(w.fmt.astype(str).values, 2))
    lv["lu"] = np.log1p(lv.usd).astype(np.float32)
    return lv


def side_stats(lv, keys, pre):
    g = lv.groupby(keys, observed=True)
    f = pd.DataFrame({pre + "cnt": g.size(), pre + "lusd_sum": np.log1p(g.usd.sum()), pre + "lusd_mean": g.lu.mean(),
                      pre + "lusd_max": g.lu.max(), pre + "lusd_std": g.lu.std(), pre + "uniq_cp": g.cp.nunique(),
                      pre + "xbank": g.xbank.mean(), pre + "xcur": g.xcur.mean()})
    fm = pd.crosstab([lv[k] for k in keys], lv.fmt, normalize="index")
    fm.columns = [pre + "fmt_" + str(c).replace(" ", "") for c in fm.columns]
    return f.join(fm)


def window_features(tx, n, lo, hi):
    w = tx[(tx.t >= lo) & (tx.t < hi)]
    nl = w[w.s != w.d]
    lv = long_view(nl)
    out = side_stats(lv[lv.dir == 0], ["v"], "out_")
    inn = side_stats(lv[lv.dir == 1], ["v"], "in_")
    f = pd.DataFrame(index=pd.RangeIndex(n)).join(out).join(inn)
    act = np.zeros(n, bool); act[w.s.values] = True; act[w.d.values] = True
    f["self_cnt"] = w[w.s == w.d].groupby("s").size().reindex(range(n)).fillna(0)
    for c in ["out_cnt", "in_cnt"]: f[c] = f[c].fillna(0)
    f["in_out_ratio"] = np.log1p(f.in_cnt) - np.log1p(f.out_cnt)
    g = lv.groupby("v")
    f["span_h"] = ((g.t.max() - g.t.min()) / 60).reindex(range(n))
    f["hour_std"] = ((lv.t % DAY) / 60).groupby(lv.v).std().reindex(range(n))
    f["n_slots"] = (lv.t // SLOT).groupby(lv.v).nunique().reindex(range(n))
    A = sp.coo_matrix((np.ones(len(nl), np.float32), (nl.s.values, nl.d.values)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float32)
    deg = np.asarray(A.sum(1)).ravel()
    f["deg"] = deg
    Dinv = sp.diags(1 / np.maximum(deg, 1))
    agg = ["out_cnt", "in_cnt", "deg", "out_xbank", "in_uniq_cp", "out_uniq_cp", "out_lusd_mean", "in_lusd_mean"]
    agg += [c for c in f.columns if c.endswith("fmt_ACH")]
    X = f[agg].fillna(0).values.astype(np.float32)
    f[[f"nb_{c}" for c in agg]] = Dinv @ (A @ X)
    f["nb2_deg"] = Dinv @ (A @ f["nb_deg"].values)
    yw = np.zeros(n, np.int8); L = w[w.label == 1]; yw[L.s.values] = 1; yw[L.d.values] = 1
    f = f[act].astype(np.float32)
    f.insert(0, "y_window", yw[act]); f.insert(0, "acct_idx", np.flatnonzero(act))
    return f


def slot_features(tx, n):
    """Rows: active (v, slot k) in [0, T_TRAIN). Features from slot k and the history before it only."""
    w = tx[(tx.t < T_TRAIN) & (tx.s != tx.d)]
    lv = long_view(w)
    lv["k"] = (lv.t // SLOT).astype(np.int16)
    f = side_stats(lv, ["v", "k"], "")
    g = lv.groupby(["v", "k"])
    f["t_first"] = g.t.min()                     # candidate onset time if the onset falls in this slot
    f["n_out"] = lv[lv.dir == 0].groupby(["v", "k"]).size().reindex(f.index).fillna(0)
    f = f.reset_index().sort_values(["v", "k"])
    gv = f.groupby("v")
    f["slot_rank"] = gv.cumcount()                                   # how many active slots before this one
    f["cum_cnt_before"] = np.log1p(gv.cnt.cumsum() - f.cnt)
    f["first_slot"] = (f.slot_rank == 0).astype(np.int8)
    f["since_first_h"] = (f.t_first - gv.t_first.transform("min")) / 60
    prev_mean = (gv.cnt.cumsum() - f.cnt) / f.slot_rank.replace(0, np.nan)
    f["burst"] = np.log1p(f.cnt) - np.log1p(prev_mean)               # activity jump vs own past slots
    prev_ach = gv.fmt_ACH.transform(lambda s: s.shift().expanding().mean()) if "fmt_ACH" in f else 0
    f["ach_jump"] = f.get("fmt_ACH", 0) - prev_ach
    f["k_rel"] = f.k / (T_TRAIN // SLOT)
    f = f.drop(columns=[c for c in f.columns if c == "label"])
    return f.astype({c: np.float32 for c in f.columns if c not in ("v", "k", "t_first")})


if __name__ == "__main__":
    tx = pd.read_parquet(f"{D}/tx.parquet")
    n = len(pd.read_parquet(f"{D}/accounts.parquet"))
    for name, (lo, hi) in {"train": (0, T_TRAIN), "test": (T_TRAIN, T_END)}.items():
        f = window_features(tx, n, lo, hi)
        f.to_parquet(f"{D}/win_{name}.parquet", index=False)
        print(name, f.shape, "pos", int(f.y_window.sum()))
    s = slot_features(tx, n)
    s.to_parquet(f"{D}/slots_train.parquet", index=False)
    print("slots", s.shape)
