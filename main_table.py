"""Main PaySim table: delay 5-7 d, both delay mechanisms, c = 0.3 and 0.1, 5 seeds.
LODA-IPW vs every other method: paired Wilcoxon over the 20 scenarios per c, Holm-corrected.
Usage: python main_table.py out.md"""
import sys, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
fs = ["results/raw/paysim1.csv", "results/raw/paysim2_illicit.csv"] + glob.glob("results/raw/ipw_*.csv") + glob.glob("results/raw/bl_*.csv") + glob.glob("results/raw/r3_i*.csv") + glob.glob("results/raw/r5_i*.csv")
d = pd.concat([pd.read_csv(f) for f in fs]); d["mode"] = d["mode"].fillna("iid")
d = d[d["mean"] >= 5].drop_duplicates(["mode", "mean", "c", "seed", "method"])
NAMES = dict(naive="Naive PU (LightGBM)", bagging="BaggingPU", nnpu="nnPU (MLP, true prior)", scar="SCAR-EM",
             sign_nnpu="SIGN-nnPU (graph PU)", pugnn="PU-GNN (Choi et al., GATv2 + nnPU)", sar_em_bd="SAR-EM (Bekker et al.)", dfm="DFM (Chapelle 2014)", dladf="DLA-DF (observed clock)", obsclock="Observed clock EM",
             loda="LODA (no IPW)", loda_ipw="LODA-IPW (proposed)", lodax_ipw="LODA-X-IPW (proposed, covariate delay)", oracle_ipw="Oracle e + IPW (upper ref.)")
out = open(sys.argv[1], "w")
for met in ["test_new_auprc", "test_new_r1", "hidden_auprc"]:
    out.write(f"\n## {met}\n")
    for c in [0.3, 0.1]:
        p = d[d.c == c].pivot_table(index=["mode", "mean", "seed"], columns="method", values=met)
        p = p.dropna(subset=["loda_ipw"])
        rows, pv = [], {}
        for m in NAMES:
            if m not in p: continue
            x = (p.loda_ipw - p[m]).dropna()
            if m != "loda_ipw" and len(x) >= 5 and (x != 0).any(): pv[m] = wilcoxon(x).pvalue
            rows.append((m, p[m].mean(), p[m].std(), len(p[m].dropna()), x.mean(), int((x > 0).sum())))
        # Holm correction (oracle is a reference, not a competitor)
        comp = sorted([(v, k) for k, v in pv.items() if k != "oracle_ipw"]); k_ = len(comp); holm = {}
        run = 0
        for i, (v, k) in enumerate(comp):
            run = max(run, min(1, (k_ - i) * v)); holm[k] = run
        out.write(f"\n### c = {c} ({len(p)} scenarios)\n\n| method | mean ± sd | n | LODA-IPW − method | LODA-IPW wins | p (Holm) |\n|---|---|---|---|---|---|\n")
        for m, mu, sd, n, dx, w in rows:
            ptxt = "" if m == "loda_ipw" else (f"{holm[m]:.2g}" if m in holm else (f"{pv[m]:.2g} (unadj.)" if m in pv else ""))
            out.write(f"| {NAMES[m]} | {mu:.4f} ± {sd:.4f} | {n} | {'' if m == 'loda_ipw' else f'{dx:+.4f}'} | {'' if m == 'loda_ipw' else f'{w}/{n}'} | {ptxt} |\n")
out.close(); print(open(sys.argv[1]).read())
