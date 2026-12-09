"""Step 1 (LODA-PU): load AMLworld HI-Small, cut at day 10, build tx + account tables.
Account id = "<bank>_<account>". Onset tau_v = time of v's first laundering tx (minutes from start).
Usage: python prepare.py <csv> <outdir>"""
import sys, numpy as np, pandas as pd

src, out = sys.argv[1], sys.argv[2]
DAY = 1440
cols = ["ts", "fb", "fa", "tb", "ta", "amt_recv", "cur_recv", "amt_paid", "cur_paid", "fmt", "label"]
df = pd.read_csv(src, header=0, names=cols, dtype={"fb": str, "fa": str, "tb": str, "ta": str})
df["ts"] = pd.to_datetime(df.ts, format="%Y/%m/%d %H:%M")
t0 = df.ts.min().normalize()
df["t"] = ((df.ts - t0).dt.total_seconds() // 60).astype(np.int32)
df = df[df.t < 10 * DAY].copy()              # generator tail after day 10 is mostly laundering (artefact)
# USD rate per currency from cross-currency pairs with USD
rates = {"US Dollar": 1.0}
x = df[(df.cur_paid != df.cur_recv) & (df.amt_paid > 0) & (df.amt_recv > 0)]
for cur in df.cur_paid.unique():
    if cur in rates: continue
    a = x[(x.cur_paid == cur) & (x.cur_recv == "US Dollar")]
    b = x[(x.cur_recv == cur) & (x.cur_paid == "US Dollar")]
    r = np.concatenate([(a.amt_recv / a.amt_paid).values, (b.amt_paid / b.amt_recv).values])
    rates[cur] = float(np.median(r)) if len(r) else np.nan
df["usd"] = (df.amt_paid * df.cur_paid.map(rates)).astype(np.float32)
src_id = df.fb + "_" + df.fa
dst_id = df.tb + "_" + df.ta
accts = pd.Index(pd.unique(np.concatenate([src_id.values, dst_id.values])))
df["s"] = accts.get_indexer(src_id).astype(np.int32)
df["d"] = accts.get_indexer(dst_id).astype(np.int32)
df["xbank"] = (df.fb != df.tb).astype(np.int8)
df["xcur"] = (df.cur_paid != df.cur_recv).astype(np.int8)
df["fmt"] = df.fmt.astype("category")
df["cur"] = df.cur_paid.astype("category")
df = df.sort_values("t", kind="stable").reset_index(drop=True)
tx = df[["t", "s", "d", "usd", "fmt", "cur", "xbank", "xcur", "label"]]
tx.to_parquet(f"{out}/tx.parquet", index=False)
n = len(accts)
L = tx[tx.label == 1]
onset = np.full(n, -1, np.int64)
ev = pd.concat([L[["s", "t"]].rename(columns={"s": "i"}), L[["d", "t"]].rename(columns={"d": "i"})]).groupby("i").t.min()
onset[ev.index.values] = ev.values
fa = pd.concat([tx[["s", "t"]].rename(columns={"s": "i"}), tx[["d", "t"]].rename(columns={"d": "i"})]).groupby("i").t.min()
first_act = np.full(n, -1, np.int64); first_act[fa.index.values] = fa.values
pd.DataFrame({"acct": accts, "onset": onset, "first_active": first_act}).to_parquet(f"{out}/accounts.parquet", index=False)
print("tx", len(tx), "laundering tx", int(tx.label.sum()), "accounts", n, "ever-illicit", int((onset >= 0).sum()))
for k in range(10):
    print("day", k, "new onsets", int(((onset >= k * DAY) & (onset < (k + 1) * DAY)).sum()))
