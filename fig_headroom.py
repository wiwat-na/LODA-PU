"""Figure 2 of the manuscript (revision): oracle headroom vs LODA gain in test AUPRC.
One point per (data set, delay mechanism, reporting rate) cell; error bars = 95% seed-block bootstrap CI.
(a) EM backbone: oracle e+IPW − SCAR-EM vs LODA − SCAR-EM (LODA-auto: AFT delay if AIC gain > 2, else pooled).
(b) Bagging backbone: oracle-weighted BaggingPU − BaggingPU vs LODA-Bag − BaggingPU.
Usage: python fig_headroom.py out.pdf out_table.md"""
import os
RAW = os.environ.get("RAW", "results/raw"); TAB = os.environ.get("TAB", "results/tables")

import sys, glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rng = np.random.default_rng(1); K = ["mode", "mean", "c", "seed"]

def ci(x, seeds, B=5000):
    us = np.unique(seeds); ix = {s: np.flatnonzero(seeds == s) for s in us}
    m = [np.mean(np.concatenate([x[ix[s]] for s in rng.choice(us, len(us))])) for _ in range(B)]
    return np.quantile(m, [.025, .975])

def load():
    ps = pd.concat([pd.read_csv(f) for f in [RAW + "/paysim1.csv", RAW + "/paysim2_illicit.csv"] + glob.glob(RAW + "/ipw_*.csv")
                    + glob.glob(RAW + "/r3_i*.csv") + glob.glob(RAW + "/r4_i*.csv") + glob.glob(RAW + "/bl_*.csv")])
    ps["mode"] = ps["mode"].fillna("iid"); ps = ps[ps["mean"] >= 5].drop_duplicates(K + ["method"]); ps["y"] = ps.test_new_auprc
    pa = pd.concat([pd.read_csv(f) for f in glob.glob(RAW + "/aic_ps_*.csv")]).drop_duplicates(K).set_index(K)
    el = pd.concat([pd.read_csv(f) for f in [RAW + "/ell_degree.csv", RAW + "/ell_iid.csv"]]); el = el[el["mean"] >= 10]; el["y"] = el.test_auprc
    ea = pd.concat([pd.read_csv(f) for f in glob.glob(RAW + "/aic_ell_*.csv")]).drop_duplicates(K).set_index(K)
    g1 = pd.read_csv(RAW + "/grid1.csv"); g1 = g1[(g1.c == 0.3) & g1["mean"].isin([1, 2]) & (g1.method == "scar")]
    hi = pd.concat([g1, pd.read_csv(RAW + "/hi_ipw.csv")]); hi["mode"] = "iid"; hi["y"] = hi.test_new_auprc
    li = pd.read_csv(RAW + "/li_ipw.csv"); li["mode"] = "iid"; li["y"] = li.test_new_auprc
    return dict(PaySim=(ps, pa), Elliptic=(el, ea), HI=(hi, None), LI=(li, None))

rows = []
for name, (d, aic) in load().items():
    p = d.pivot_table(index=K, columns="method", values="y")
    if aic is not None and "lodax_ipw" in p:
        ux = (aic.aic_aft < aic.aic_pooled - 2).reindex(p.index).fillna(False).values
        p["loda_auto"] = np.where(ux, p.lodax_ipw, p.loda_ipw)
    else: p["loda_auto"] = p.loda_ipw
    for (mo, c), g in p.groupby(level=["mode", "c"]):
        s = g.index.get_level_values("seed").values
        for bb, ref, orc, lo in [("EM", "scar", "oracle_ipw", "loda_auto"), ("Bagging", "bagging", "bag_oracle", "bag_ipw")]:
            if not {ref, orc, lo} <= set(g.columns): continue
            q = g[[ref, orc, lo]].dropna()
            if len(q) == 0: continue
            sq = q.index.get_level_values("seed").values
            a, b = (q[orc] - q[ref]).values, (q[lo] - q[ref]).values
            rows.append(dict(backbone=bb, data=name, mech=mo, c=c, n=len(q), head=a.mean(), head_lo=ci(a, sq)[0], head_hi=ci(a, sq)[1],
                             gain=b.mean(), gain_lo=ci(b, sq)[0], gain_hi=ci(b, sq)[1]))
R = pd.DataFrame(rows)
lab = {"PaySim": "PaySim", "Elliptic": "Elliptic", "HI": "AMLworld HI-Small", "LI": "AMLworld LI-Small"}
col = {"PaySim": "#1f77b4", "Elliptic": "#d95f02", "HI": "#1b9e77", "LI": "#7570b3"}
mk = {("iid", 0.3): "o", ("iid", 0.1): "s", ("illicit", 0.3): "^", ("illicit", 0.1): "v", ("degree", 0.3): "D", ("degree", 0.1): "P"}
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
for i, bb in enumerate(["EM", "Bagging"]):
    A = ax[i]; S = R[R.backbone == bb]
    for _, r in S.iterrows():
        A.errorbar(r["head"], r.gain, xerr=[[r["head"] - r.head_lo], [r.head_hi - r["head"]]], yerr=[[r.gain - r.gain_lo], [r.gain_hi - r.gain]],
                   fmt=mk[(r.mech, r.c)], color=col[r.data], ms=6, elinewidth=0.8, capsize=2, mfc="white" if r.c == 0.1 else col[r.data])
    lim = [min(S.head_lo.min(), S.gain_lo.min()) - 0.01, max(S.head_hi.max(), S.gain_hi.max()) + 0.01]
    A.plot(lim, lim, ls="--", c="grey", lw=0.8); A.axhline(0, c="k", lw=0.5); A.axvline(0, c="k", lw=0.5)
    A.set_xlim(lim); A.set_ylim(lim)
    A.set_xlabel("Oracle reference − " + ("SCAR-EM" if bb == "EM" else "BaggingPU") + " (Δ test AUPRC)")
    A.set_ylabel("LODA-PU − " + ("SCAR-EM" if bb == "EM" else "BaggingPU") + " (Δ test AUPRC)")
    A.set_title(f"({'ab'[i]}) {bb} backbone", fontsize=10)
from matplotlib.lines import Line2D
h = [Line2D([], [], color=col[k], marker="o", ls="", label=lab[k]) for k in col]
h += [Line2D([], [], color="k", marker=mk[k], ls="", mfc="white" if k[1] == 0.1 else "k", label=f"{k[0]}, c={k[1]}") for k in mk]
fig.legend(handles=h, loc="lower center", ncol=5, fontsize=8, frameon=False)
fig.tight_layout(rect=[0, 0.12, 1, 1]); fig.savefig(sys.argv[1])
with open(sys.argv[2], "w") as f: f.write(R.round(4).to_markdown(index=False))
R.to_csv(sys.argv[2].replace(".md", ".csv"), index=False)
print(R.round(4).to_string())
