"""Delay correction as a plug-in: each base learner vs its LODA-corrected version, plus best baseline vs best LODA.
Usage: python plugin_table.py out.md"""
import sys, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
k = ["mode", "mean", "c", "seed"]
ps = pd.concat([pd.read_csv(f) for f in ["results/raw/paysim1.csv", "results/raw/paysim2_illicit.csv"] + glob.glob("results/raw/ipw_*.csv")
                + glob.glob("results/raw/bl_*.csv") + glob.glob("results/raw/r3_i*.csv") + glob.glob("results/raw/r4_i*.csv") + glob.glob("results/raw/r5_i*.csv")])
ps["mode"] = ps["mode"].fillna("iid"); ps = ps[ps["mean"] >= 5]; ps["test"] = ps.test_new_auprc
el = pd.concat([pd.read_csv(f) for f in ["results/raw/ell_degree.csv", "results/raw/ell_iid.csv"]]); el = el[el["mean"] >= 10]; el["test"] = el.test_auprc
BASE = ["naive", "bagging", "nnpu", "sign_nnpu", "pugnn", "scar", "sar_em_bd", "dfm", "dladf"]
pv = lambda x: wilcoxon(x).pvalue if (x != 0).any() and len(x) >= 5 else 1.0
out = open(sys.argv[1], "w")
for met in ["test", "hidden_auprc"]:
    out.write(f"\n## {met}\n\n| data | delay | c | n | SCAR-EM → LODA-IPW | BaggingPU → LODA-Bag | best baseline | best LODA | best LODA − best baseline (wins, p) |\n|---|---|---|---|---|---|---|---|---|\n")
    for name, d in [("PaySim", ps), ("Elliptic", el)]:
        for (mo, c), g in d.groupby(["mode", "c"]):
            p = g.pivot_table(index=k, columns="method", values=met).dropna(subset=["bag_ipw", "loda_ipw", "bagging", "scar"])
            x1 = p.loda_ipw - p.scar; x2 = p.bag_ipw - p.bagging
            bb = max([m for m in BASE if m in p], key=lambda m: p[m].mean())
            bl = max(["loda_ipw", "bag_ipw", "bag_ipw_neg"], key=lambda m: p[m].mean())
            x3 = p[bl] - p[bb]
            out.write(f"| {name} | {mo} | {c} | {len(p)} | {p.scar.mean():.3f} → {p.loda_ipw.mean():.3f} ({(x1 > 0).sum()}/{len(p)}, p {pv(x1):.2g}) | "
                      f"{p.bagging.mean():.3f} → {p.bag_ipw.mean():.3f} ({(x2 > 0).sum()}/{len(p)}, p {pv(x2):.2g}) | {bb} {p[bb].mean():.3f} | {bl} {p[bl].mean():.3f} | "
                      f"{x3.mean():+.3f} ({(x3 > 0).sum()}/{len(p)}, p {pv(x3):.2g}) |\n")
out.close(); print(open(sys.argv[1]).read())
