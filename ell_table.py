"""Elliptic table: delay 10/17 steps, c 0.3/0.1, 5 seeds, per delay mechanism. Best proposed variant vs others (Wilcoxon, Holm).
Usage: python ell_table.py out.md"""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
NAMES = dict(naive="Naive PU", bagging="BaggingPU", nnpu="nnPU", sign_nnpu="SIGN-nnPU", pugnn="PU-GNN", scar="SCAR-EM", sar_em_bd="SAR-EM (Bekker)",
             dfm="DFM", dladf="DLA-DF", loda="LODA (no IPW)", loda_ipw="LODA-IPW", lodax_ipw="LODA-X-IPW", oracle_ipw="Oracle e + IPW")
out = open(sys.argv[1], "w")
for mode in ["degree", "iid"]:
    d = pd.read_csv(f"results/raw/ell_{mode}.csv"); d = d[d["mean"] >= 10]
    for met in ["test_auprc", "test_auprc_pre43", "hidden_auprc"]:
        out.write(f"\n## Elliptic, delay mechanism = {mode}, {met}\n")
        for c in [0.3, 0.1]:
            p = d[d.c == c].pivot_table(index=["mean", "seed"], columns="method", values=met).dropna()
            ref = "lodax_ipw"; pv = {}
            for m in NAMES:
                if m in p and m not in (ref, "oracle_ipw"):
                    x = p[ref] - p[m]; pv[m] = wilcoxon(x).pvalue if (x != 0).any() else 1.0
            comp = sorted((v, k) for k, v in pv.items()); holm, run = {}, 0
            for i, (v, k) in enumerate(comp): run = max(run, min(1, (len(comp) - i) * v)); holm[k] = run
            out.write(f"\n### c = {c} ({len(p)} scenarios)\n\n| method | mean ± sd | LODA-X-IPW − method | wins | p (Holm) |\n|---|---|---|---|---|\n")
            for m in NAMES:
                if m not in p: continue
                x = p[ref] - p[m]
                out.write(f"| {NAMES[m]} | {p[m].mean():.4f} ± {p[m].std():.4f} | {'' if m == ref else f'{x.mean():+.4f}'} | "
                          f"{'' if m == ref else f'{(x > 0).sum()}/{len(x)}'} | {holm[m]:.2g} |\n" if m in holm else
                          f"| {NAMES[m]} | {p[m].mean():.4f} ± {p[m].std():.4f} | {'' if m == ref else f'{x.mean():+.4f}'} | {'' if m == ref else f'{(x > 0).sum()}/{len(x)}'} | |\n")
out.close(); print(open(sys.argv[1]).read())
