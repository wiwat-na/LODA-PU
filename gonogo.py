"""Per (mode, mean delay, c): mean over seeds and paired LODA/oracle vs SCAR-EM (Wilcoxon). Usage: python gonogo.py out.md in1.csv [in2.csv ...]"""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
d = pd.concat([pd.read_csv(f) for f in sys.argv[2:]]); d["mode"] = d["mode"].fillna("iid")
out = open(sys.argv[1], "w")
def pv(x): return wilcoxon(x).pvalue if len(x) >= 5 and (x != 0).any() else np.nan
for met in ["test_new_auprc", "hidden_auprc"]:
    out.write(f"\n## {met}\n\n| mode | mean d | c | n | naive | SCAR-EM | LODA | oracle e | LODA−SCAR | wins | p | oracle−SCAR | p |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for (mo, m, c), g in d.groupby(["mode", "mean", "c"]):
        p = g.pivot_table(index="seed", columns="method", values=met).dropna()
        a, o = p.loda - p.scar, p.oracle_e - p.scar
        out.write(f"| {mo} | {m:g} | {c:g} | {len(p)} | {p.naive.mean():.4f} | {p.scar.mean():.4f} | {p.loda.mean():.4f} | {p.oracle_e.mean():.4f} | "
                  f"{a.mean():+.4f} | {(a > 0).sum()}/{len(a)} | {pv(a):.3g} | {o.mean():+.4f} | {pv(o):.3g} |\n")
    p = d.pivot_table(index=["mode", "mean", "c", "seed"], columns="method", values=met).dropna()
    a = p.loda - p.scar
    out.write(f"\nPooled: LODA−SCAR {a.mean():+.4f}, wins {(a > 0).sum()}/{len(a)}, p = {pv(a):.3g}\n")
out.close(); print(open(sys.argv[1]).read())
