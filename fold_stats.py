"""Rolling temporal folds (review M02): per-fold and pooled paired comparisons on PaySim test_new AUPRC.
Folds: main split (rev_*.csv, train h0-248, test h496-743) + fold{S} (train S..S+248, test S+248..S+496)."""
import os
RAW = os.environ.get("RAW", "results/raw"); TAB = os.environ.get("TAB", "results/tables")

import glob, os, sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
R = RAW
M = ["em_const_0", "em_const_1", "em_haz_1", "dfm", "oracle_ipw", "naive", "bagging"]
NAME = dict(em_const_0="SCAR-EM", em_const_1="SCAR-EM+IPW", em_haz_1="LODA-IPW", dfm="DFM", oracle_ipw="Oracle e+IPW", naive="Naive PU", bagging="BaggingPU")
rows = []
for f in glob.glob(f"{R}/rev_*_c*.csv"):
    rows.append(pd.read_csv(f).assign(fold="main"))
for f in glob.glob(f"{R}/fold*_*_c*.csv"):
    S = os.path.basename(f).split("_")[0][4:]; rows.append(pd.read_csv(f).assign(fold=f"h{S}"))
d = pd.concat(rows); d = d[d.method.isin(M)]
k = ["fold", "c", "mode", "mean", "seed"]
p = d.pivot_table(index=k, columns="method", values="test_new_auprc").dropna()
FO = ["main", "h0", "h124", "h248"]
def boot(x, rng=np.random.default_rng(0), B=10000):
    x = np.asarray(x); b = rng.choice(x, (B, len(x))).mean(1); return np.percentile(b, [2.5, 97.5])
out = ["# Rolling temporal folds, PaySim (test AUPRC, new-account cohort)\n"]
tex = []
for c in [0.3, 0.1]:
    out.append(f"\n## c = {c}\n\n| fold | n | " + " | ".join(NAME[m] for m in M) + " | LODA-SCAR | wins | p | LODA-DFM | wins | p |\n|" + "---|" * (len(M) + 8))
    for fo in FO + ["pooled"]:
        q = p.xs(c, level="c") if fo == "pooled" else p.xs((fo, c), level=("fold", "c")) if (fo, c) in p.index.droplevel([2, 3, 4]) else None
        if q is None or len(q) == 0: continue
        a, b = q.em_haz_1 - q.em_const_0, q.em_haz_1 - q.dfm
        pa, pb = wilcoxon(a).pvalue, wilcoxon(b).pvalue
        ca, cb = boot(a), boot(b)
        out.append(f"| {fo} | {len(q)} | " + " | ".join(f"{q[m].mean():.3f}" for m in M) +
                   f" | {a.mean():+.3f} [{ca[0]:+.3f}, {ca[1]:+.3f}] | {(a>0).sum()}/{len(a)} | {pa:.3g} | {b.mean():+.3f} [{cb[0]:+.3f}, {cb[1]:+.3f}] | {(b>0).sum()}/{len(b)} | {pb:.3g} |")
        o = q.oracle_ipw - q.em_const_0
        tex.append((c, fo, len(q), q.em_const_0.mean(), q.em_const_1.mean(), q.em_haz_1.mean(), q.dfm.mean(), q.bagging.mean(), o.mean(), a.mean(), ca, pa, b.mean(), cb, pb))
open(f"{TAB}/fold_stats.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
# LaTeX table
fmt = lambda v: f"{v:+.3f}".replace("-", "$-$")
L = [r"\begin{tabular}{@{}llccccccccc@{}}", r"\toprule",
     r"$c$ & Window & $n$ & SCAR-EM & SCAR-EM+IPW & LODA-IPW & DFM & BaggingPU & Oracle$-$SCAR & LODA$-$SCAR [95\% CI] & LODA$-$DFM [95\% CI] \\", r"\midrule"]
lab = dict(main="h0--248 / h496--743 (main)", h0="h0--248 / h248--496", h124="h124--372 / h372--620", h248="h248--496 / h496--743", pooled="pooled")
for i, (c, fo, n, s0, s1, lo, df, bg, o, a, ca, pa, b, cb, pb) in enumerate(tex):
    if i and fo == "main": L.append(r"\midrule")
    L.append(f"{c} & {lab[fo]} & {n} & {s0:.3f} & {s1:.3f} & {lo:.3f} & {df:.3f} & {bg:.3f} & {fmt(o)} & {fmt(a)} [{fmt(ca[0])}, {fmt(ca[1])}] & {fmt(b)} [{fmt(cb[0])}, {fmt(cb[1])}] \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
os.makedirs(f"{TAB}/tex", exist_ok=True); open(f"{TAB}/tex/folds.tex", "w").write("\n".join(L) + "\n")
