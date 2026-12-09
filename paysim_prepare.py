"""PaySim for LODA-PU. Unit: customer destination accounts (C...); mule = receives >= 1 fraudulent tx.
Onset = first fraud receipt. Time t = (step - 1) * 60 minutes. Train window steps 1-248, test 497-743
(same split as the first paper's protocol). Balance columns are not used (they leak the label).
Writes the same files as prepare.py + features.py, so run_hi_small.py runs on it with TEND_MIN=14880.
Usage: python paysim_prepare.py <csv> <outdir> [origin_hours]
With origin_hours S (rolling temporal folds), time is shifted by -S hours, earlier transactions are dropped,
and the test window is the 248 hours right after the training window (steps S+249 .. S+496)."""
import sys, numpy as np, pandas as pd
import features as FE

src, out = sys.argv[1], sys.argv[2]
S = int(sys.argv[3]) if len(sys.argv) > 3 else None
T_TR, T_TE0, T_TE1 = (248 * 60, 496 * 60, 743 * 60) if S is None else (248 * 60, 248 * 60, 496 * 60)
df = pd.read_csv(src, usecols=["step", "type", "amount", "nameOrig", "nameDest", "isFraud"])
df = df[df.nameDest.str.startswith("C")]
df["t"] = ((df.step - 1) * 60).astype(np.int32)
if S is not None:
    df["t"] = df.t - S * 60
    df = df[(df.t >= 0) & (df.t < T_TE1)]
accts = pd.Index(pd.unique(np.concatenate([df.nameDest.values, df.nameOrig.values])))   # destinations first
n = len(accts)
tx = pd.DataFrame({"t": df.t.values, "s": accts.get_indexer(df.nameOrig).astype(np.int32),
                   "d": accts.get_indexer(df.nameDest).astype(np.int32), "usd": df.amount.values.astype(np.float32),
                   "fmt": pd.Categorical(df.type.values), "cur": pd.Categorical(["X"] * len(df)),
                   "xbank": np.int8(0), "xcur": np.int8(0), "label": df.isFraud.values.astype(np.int8)})
tx = tx.sort_values("t", kind="stable").reset_index(drop=True)
tx.to_parquet(f"{out}/tx.parquet", index=False)
F = tx[tx.label == 1]
onset = np.full(n, -1, np.int64)
fo = F.groupby("d").t.min(); onset[fo.index.values] = fo.values
fa = tx.groupby("d").t.min(); first_act = np.full(n, -1, np.int64); first_act[fa.index.values] = fa.values
pd.DataFrame({"acct": accts, "onset": onset, "first_active": first_act}).to_parquet(f"{out}/accounts.parquet", index=False)
print("tx", len(tx), "accounts", n, "mules", int((onset >= 0).sum()))
for name, (lo, hi) in {"train": (0, T_TR), "test": (T_TE0, T_TE1)}.items():
    w = tx[(tx.t >= lo) & (tx.t < hi)]
    dest = np.zeros(n, bool); dest[w.d.values] = True
    f = FE.window_features(tx, n, lo, hi)
    f = f[dest[f.acct_idx.values]].copy()
    yw = np.zeros(n, np.int8); yw[w[w.label == 1].d.values] = 1        # only destinations are mules
    f["y_window"] = yw[f.acct_idx.values]
    f.to_parquet(f"{out}/win_{name}.parquet", index=False)
    print(name, f.shape, "pos", int(f.y_window.sum()))
FE.T_TRAIN = T_TR
s = FE.slot_features(tx, n)
keep = np.zeros(n, bool); keep[tx[tx.t < T_TR].d.values] = True
s = s[keep[s.v.values]]
s.to_parquet(f"{out}/slots_train.parquet", index=False)
print("slots", s.shape)
