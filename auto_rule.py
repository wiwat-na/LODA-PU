"""LODA-auto: per scenario, use LODA-X-IPW when the covariate-dependent delay (AFT) has lower AIC than the pooled
log-normal on the labeled delays (both truncation-corrected), else LODA-IPW. Selection uses labeled data only.
Usage: python auto_rule.py out.md"""
import sys, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
out = open(sys.argv[1], "w")
def auto(d, k, met, aic):
    p = d.pivot_table(index=k, columns="method", values=met)
    a = aic.drop_duplicates(k).set_index(k)
    p = p.join(a[["aic_aft", "aic_pooled"]], how="inner").dropna(subset=["loda_ipw", "lodax_ipw"])
    p["use_x"] = p.aic_aft < p.aic_pooled - 2           # require a clear AIC gain (> 2)
    p["loda_auto"] = np.where(p.use_x, p.lodax_ipw, p.loda_ipw)
    return p
# PaySim
k = ["mode", "mean", "c", "seed"]
fs = ["results/raw/paysim1.csv", "results/raw/paysim2_illicit.csv"] + glob.glob("results/raw/ipw_*.csv") + glob.glob("results/raw/bl_*.csv") + glob.glob("results/raw/r3_i*.csv")
d = pd.concat([pd.read_csv(f) for f in fs]); d["mode"] = d["mode"].fillna("iid"); d = d[d["mean"] >= 5]
aic = pd.concat([pd.read_csv(f) for f in glob.glob("results/raw/aic_ps_*.csv")])
ell_aic = pd.concat([pd.read_csv(f) for f in glob.glob("results/raw/aic_ell_*.csv")])
ell = pd.concat([pd.read_csv(f) for f in glob.glob("results/raw/ell_degree.csv") + glob.glob("results/raw/ell_iid.csv")]); ell = ell[ell["mean"] >= 10]
for name, dd, kk, met, aa in [("PaySim", d, k, "test_new_auprc", aic), ("PaySim", d, k, "hidden_auprc", aic),
                              ("Elliptic", ell, k, "test_auprc", ell_aic), ("Elliptic", ell, k, "hidden_auprc", ell_aic)]:
    p = auto(dd, kk, met, aa)
    out.write(f"\n## {name}, {met}\n\n| mode | c | n | AFT chosen | SCAR-EM | best other baseline | LODA-IPW | LODA-X-IPW | LODA-auto | auto − SCAR (wins, p) | auto − best other (wins, p) |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    others = [m for m in ["naive", "bagging", "nnpu", "sign_nnpu", "scar", "sar_em_bd", "dfm", "dladf"] if m in p]
    for (mo, c), q in p.groupby(["mode", "c"]):
        best = max(others, key=lambda m: q[m].mean())
        x1 = q.loda_auto - q.scar; x2 = q.loda_auto - q[best]
        pv = lambda x: wilcoxon(x).pvalue if (x != 0).any() else 1
        out.write(f"| {mo} | {c} | {len(q)} | {int(q.use_x.sum())}/{len(q)} | {q.scar.mean():.4f} | {best} {q[best].mean():.4f} | {q.loda_ipw.mean():.4f} | {q.lodax_ipw.mean():.4f} | {q.loda_auto.mean():.4f} | "
                  f"{x1.mean():+.4f} ({(x1 > 0).sum()}/{len(q)}, {pv(x1):.2g}) | {x2.mean():+.4f} ({(x2 > 0).sum()}/{len(q)}, {pv(x2):.2g}) |\n")
out.close(); print(open(sys.argv[1]).read())
