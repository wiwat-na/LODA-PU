"""Oracle-headroom table (paper Table 'headroom') and Figure 'headroom' data.
For each data set / delay mechanism / reporting rate: SCAR-EM test AUPRC, gain of the oracle propensity (oracle_ipw)
and of LODA (LODA-IPW; LODA-X-IPW on Elliptic) over SCAR-EM, paired over scenarios (wins, two-sided Wilcoxon, unadjusted).
Also the bagging backbone: BaggingPU vs bag_oracle and best LODA-Bag variant.
Usage: python headroom.py results/headroom.md [results/headroom.csv]"""
import sys, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon

R = "results/raw/"
rd = lambda *fs: pd.concat([pd.read_csv(R + f) for f in fs])
ps = rd("paysim1.csv", "paysim2_illicit.csv", "ipw_iid.csv", "ipw_illicit.csv", "bl_iid.csv", "bl_illicit.csv",
        "r3_iid.csv", "r3_illicit.csv", "r4_iid.csv", "r4_illicit.csv")
ps = ps[ps["mean"] >= 5]
el = rd("ell_degree.csv", "ell_iid.csv"); el = el[el["mean"] >= 10]
hi = rd("grid1.csv", "hi_ipw.csv"); hi["mode"] = "iid"; hi = hi[hi.c == 0.3]
li = rd("li_ipw.csv")
for d in (ps, el, hi, li): d["mode"] = d["mode"].fillna("iid")
ps["test"] = ps.test_new_auprc; hi["test"] = hi.test_new_auprc; li["test"] = li.test_new_auprc; el["test"] = el.test_auprc

SETS = [("AMLworld HI-Small", hi, "loda_ipw"), ("AMLworld LI-Small", li, "loda_ipw"),
        ("PaySim", ps, "loda_ipw"), ("Elliptic", el, "lodax_ipw")]


def pair(p, a, b):
    if a not in p or b not in p: return None
    x = (p[a] - p[b]).dropna()
    if len(x) == 0: return None
    pv = wilcoxon(x).pvalue if (x != 0).any() else 1.0
    return x.mean(), int((x > 0).sum()), len(x), pv


fmt = lambda r: "" if r is None else f"{r[0]:+.3f} ({r[1]}/{r[2]}, {r[3]:.2g})"
rows = []
out = open(sys.argv[1], "w")
out.write("| data, mechanism | c | n | SCAR-EM | Oracle − SCAR | LODA − SCAR | BaggingPU | Bag-oracle − BaggingPU | best LODA-Bag − BaggingPU |\n"
          "|---|---|---|---|---|---|---|---|---|\n")
for name, d, lm in SETS:
    for mode in sorted(d["mode"].unique()):
        for c in [0.3, 0.1]:
            p = d[(d["mode"] == mode) & (d.c == c)].pivot_table(index=["mean", "seed"], columns="method", values="test")
            if p.empty or "scar" not in p: continue
            p = p.dropna(subset=["scar", lm])
            o, l = pair(p, "oracle_ipw", "scar"), pair(p, lm, "scar")
            b = bo = bl = None
            if "bagging" in p:
                bag = p.dropna(subset=["bagging"])
                bo = pair(bag, "bag_oracle", "bagging")
                cands = [m for m in ("bag_ipw", "bag_ipw_neg") if m in bag]
                if cands:
                    best = max(cands, key=lambda m: bag[m].mean()); bl = pair(bag, best, "bagging")
                b = bag.bagging.mean()
            out.write(f"| {name}, {mode} | {c} | {len(p)} | {p.scar.mean():.3f} | {fmt(o)} | {fmt(l)} | "
                      f"{'' if b is None else f'{b:.3f}'} | {fmt(bo)} | {fmt(bl)} |\n")
            rows.append(dict(data=name, mode=mode, c=c, n=len(p), scar=p.scar.mean(),
                             oracle_gain=None if o is None else o[0], loda_gain=None if l is None else l[0],
                             bag_oracle_gain=None if bo is None else bo[0], loda_bag_gain=None if bl is None else bl[0]))
out.close()
if len(sys.argv) > 2: pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
print(open(sys.argv[1]).read())
