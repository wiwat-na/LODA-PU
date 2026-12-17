"""LaTeX tables for the revised manuscript, computed from the saved per-scenario CSVs.
Writes $TAB/tex/{paysim,elliptic,headroom}.tex and, when $RAW/rev_*.csv exist,
{ablation,csens,practical}.tex.  Usage: python make_tex_tables.py"""
import os
RAW = os.environ.get("RAW", "results/raw"); TAB = os.environ.get("TAB", "results/tables")

import glob, os, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon

OUT = TAB + "/tex"; os.makedirs(OUT, exist_ok=True)
K = ["mode", "mean", "c", "seed"]; B = 10000; rng = np.random.default_rng(0)


def boot(x, seeds):
    us = np.unique(seeds); ix = {s: np.flatnonzero(seeds == s) for s in us}
    m = np.array([np.mean(np.concatenate([x[ix[s]] for s in rng.choice(us, len(us))])) for _ in range(B)])
    return np.quantile(m, [.025, .975])


def wx(x):
    x = np.asarray(x)
    return np.nan if len(x) < 5 or not (x != 0).any() else wilcoxon(x).pvalue


def holm(p):
    k = sorted([m for m in p if np.isfinite(p[m])], key=lambda m: p[m]); out, run = {}, 0
    for i, m in enumerate(k):
        run = max(run, min(1, (len(k) - i) * p[m])); out[m] = run
    return out


def fp(p):
    if not np.isfinite(p): return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def fd(x): return f"{x:+.3f}".replace("-", "$-$")


def comp(p, ref, methods):
    """rows: method -> (mean, sd, n, diff, lo, hi, wins, praw); Holm over non-oracle methods."""
    seeds = p.index.get_level_values("seed").values
    res, pr = {}, {}
    for m in methods:
        if m not in p or m == ref: continue
        q = p[[ref, m]].dropna(); s = q.index.get_level_values("seed").values
        x = (q[ref] - q[m]).values
        lo, hi = boot(x, s); pr[m] = wx(x)
        res[m] = (p[m].mean(), p[m].std(), len(q), x.mean(), lo, hi, int((x > 0).sum()), pr[m])
    return res, holm({m: v for m, v in pr.items() if "oracle" not in m})


NAMES = dict(naive="Naive PU", bagging="BaggingPU", nnpu="nnPU", scar="SCAR-EM", sar_em_bd="SAR-EM", dfm="DFM",
             dladf="DLA-DF", obsclock="Observed-clock EM", sign_nnpu="SIGN-nnPU", pugnn="PU-GNN (adapted)",
             loda="LODA (no IPW)", loda_ipw="LODA-IPW (pooled delay)", lodax_ipw="LODA-X-IPW (covariate delay)",
             loda_auto="LODA-auto (AIC rule)", bag_ipw="LODA-Bag", bag_ipw_neg="LODA-Bag+neg",
             oracle_ipw="Oracle $e$+IPW (reference)", bag_oracle="Oracle $e$ BaggingPU (reference)")

# ------------------------------------------------------------------ PaySim
fs = ([RAW + "/paysim1.csv", RAW + "/paysim2_illicit.csv"] + glob.glob(RAW + "/ipw_*.csv") + glob.glob(RAW + "/bl_*.csv")
      + glob.glob(RAW + "/r3_i*.csv") + glob.glob(RAW + "/r4_i*.csv") + glob.glob(RAW + "/r5_i*.csv"))
d = pd.concat([pd.read_csv(f) for f in fs]); d["mode"] = d["mode"].fillna("iid")
d = d[d["mean"] >= 5].drop_duplicates(K + ["method"])
aic = pd.concat([pd.read_csv(f) for f in glob.glob(RAW + "/aic_ps_*.csv")]).drop_duplicates(K).set_index(K)
ux_ps = (aic.aic_aft < aic.aic_pooled - 2)
BASE = ["naive", "bagging", "nnpu", "scar", "sar_em_bd", "dfm", "dladf", "obsclock", "sign_nnpu", "pugnn"]
PROP = ["loda", "loda_ipw", "lodax_ipw", "loda_auto", "bag_ipw", "bag_ipw_neg"]
L = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
     r"Method & AUPRC & \multicolumn{2}{c}{LODA-auto $-$ method} & \multicolumn{3}{c}{LODA-IPW $-$ method} \\",
     r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}",
     r" & mean $\pm$ s.d. & $\Delta$ [95\% CI] & $p_{\text{Holm}}$ & $\Delta$ [95\% CI] (wins) & $p_{\text{raw}}$ & $p_{\text{Holm}}$ \\", r"\midrule"]
for c in [0.3, 0.1]:
    p = d[d.c == c].pivot_table(index=K, columns="method", values="test_new_auprc")
    p["loda_auto"] = np.where(ux_ps.reindex(p.index).fillna(False).values, p.lodax_ipw, p.loda_ipw)
    p = p.dropna(subset=["loda_ipw"])
    rA, hA = comp(p, "loda_auto", BASE + PROP + ["oracle_ipw"])
    rI, hI = comp(p, "loda_ipw", BASE + PROP + ["oracle_ipw"])
    L.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{Reporting rate $c={c}$ ({len(p)} scenarios; PU-GNN 12)}}}} \\")
    for m in BASE + PROP + ["oracle_ipw"]:
        if m not in p: continue
        if m == "oracle_ipw": L.append(r"\addlinespace")
        mu, sd = p[m].mean(), p[m].std()
        a = rA.get(m); i_ = rI.get(m)
        ca = "" if a is None else f"{fd(a[3])} [{fd(a[4])}, {fd(a[5])}] & {fp(hA[m]) if m in hA else '--'}"
        ci = "" if i_ is None else f"{fd(i_[3])} [{fd(i_[4])}, {fd(i_[5])}] ({i_[6]}/{i_[2]}) & {fp(i_[7])} & {fp(hI[m]) if m in hI else '--'}"
        if a is None: ca = " & "
        if i_ is None: ci = " & & "
        nm = NAMES[m]; nm = rf"\textbf{{{nm}}}" if m in ("loda_auto", "loda_ipw") else nm
        L.append(f"{nm} & {mu:.3f} $\\pm$ {sd:.3f} & {ca} & {ci} \\\\")
        if m == "pugnn": L.append(r"\addlinespace")
    if c == 0.3: L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/paysim.tex", "w").write("\n".join(L))

# ------------------------------------------------------------------ Elliptic
el = pd.concat([pd.read_csv(f) for f in [RAW + "/ell_degree.csv", RAW + "/ell_iid.csv"]]); el = el[el["mean"] >= 10]
ea = pd.concat([pd.read_csv(f) for f in glob.glob(RAW + "/aic_ell_*.csv")]).drop_duplicates(K).set_index(K)
ux_el = (ea.aic_aft < ea.aic_pooled - 2)
EB = ["naive", "bagging", "nnpu", "sign_nnpu", "pugnn", "scar", "sar_em_bd", "dfm", "dladf"]
EP = ["loda_ipw", "lodax_ipw", "loda_auto", "bag_ipw", "bag_ipw_neg"]
cells = [("degree", 0.3), ("degree", 0.1), ("iid", 0.3), ("iid", 0.1)]
P = {}
for mo, c in cells:
    p = el[(el["mode"] == mo) & (el.c == c)].pivot_table(index=K, columns="method", values="test_auprc")
    p["loda_auto"] = np.where(ux_el.reindex(p.index).fillna(False).values, p.lodax_ipw, p.loda_ipw)
    P[(mo, c)] = p
L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r" & \multicolumn{2}{c}{Degree mechanism} & \multicolumn{2}{c}{iid mechanism} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Method & $c=0.3$ & $c=0.1$ & $c=0.3$ & $c=0.1$ \\", r"\midrule"]
best = {k: max(P[k][m].mean() for m in EB + EP) for k in cells}
for m in EB + EP + ["oracle_ipw", "bag_oracle"]:
    if m in ("loda_ipw", "oracle_ipw"): L.append(r"\midrule")
    row = []
    for k in cells:
        v = P[k][m]; s = f"{v.mean():.3f} $\\pm$ {v.std():.3f}"
        row.append(rf"\textbf{{{s}}}" if abs(v.mean() - best[k]) < 1e-12 else s)
    L.append(f"{NAMES[m]} & " + " & ".join(row) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/elliptic.tex", "w").write("\n".join(L))
# Elliptic paired comparisons for the text
with open(f"{OUT}/elliptic_tests.md", "w") as f:
    for k in cells:
        for ref in ["loda_auto", "bag_ipw", "bag_ipw_neg"]:
            r, h = comp(P[k], ref, EB + EP)
            f.write(f"\n{k} ref {ref}\n")
            for m, v in r.items():
                f.write(f"  {m}: d={v[3]:+.4f} [{v[4]:+.4f},{v[5]:+.4f}] wins {v[6]}/{v[2]} praw {v[7]:.3g} pholm {h.get(m, np.nan):.3g}\n")

# ------------------------------------------------------------------ headroom (both backbones), from fig_headroom.py output
R = pd.read_csv(TAB + "/fig_headroom_points.csv")
lab = {"PaySim": "PaySim", "Elliptic": "Elliptic", "HI": "AMLworld HI-Small", "LI": "AMLworld LI-Small"}
mech = {"iid": "iid", "illicit": "illicit-count", "degree": "degree"}
L = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
     r"Backbone & Data, mechanism & $c$ & $n$ & Reference & Oracle $-$ reference [95\% CI] & \loda{} $-$ reference [95\% CI] \\", r"\midrule"]
order = {"HI": 0, "LI": 1, "PaySim": 2, "Elliptic": 3}
for bb in ["EM", "Bagging"]:
    S = R[R.backbone == bb].copy(); S["o"] = S.data.map(order); S = S.sort_values(["o", "mech", "c"], ascending=[True, True, False])
    for _, r in S.iterrows():
        ref = "SCAR-EM" if bb == "EM" else "BaggingPU"
        L.append(f"{bb} & {lab[r.data]}, {mech[r.mech]} & {r.c} & {int(r.n)} & {ref} & {fd(r['head'])} [{fd(r.head_lo)}, {fd(r.head_hi)}] & {fd(r.gain)} [{fd(r.gain_lo)}, {fd(r.gain_hi)}] \\\\")
    if bb == "EM": L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/headroom.tex", "w").write("\n".join(L))

# ------------------------------------------------------------------ revision runs (ablation, c sensitivity, practical metrics)
rv = sorted(glob.glob(RAW + "/rev_*_c*.csv"))
if rv:
    r = pd.concat([pd.read_csv(f) for f in rv]); r["mode"] = r["mode"].fillna("iid")
    r.to_csv(TAB + "/rev_all.csv", index=False)
    ABL = [("const", "constant ($e$ = $c$, SCAR)"), ("obs", "observed clock (first activity)"), ("unif", "uniform latent onset"),
           ("haz", "hazard latent onset (\\loda{})"), ("orc", "true onset (reference)")]
    L = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
         r"$c$ & Onset model & AUPRC, IPW off & AUPRC, IPW on & IPW effect [95\% CI] & vs.\ constant+IPW [95\% CI] & $p_{\text{Holm}}$ \\", r"\midrule"]
    for c in [0.3, 0.1]:
        p = r[r.c == c].pivot_table(index=K, columns="method", values="test_new_auprc")
        if "em_const_1" not in p: continue
        seeds = p.index.get_level_values("seed").values
        pv = {}; rows = []
        for cl, nm in ABL:
            a, b = f"em_{cl}_0", f"em_{cl}_1"
            if a not in p or b not in p: continue
            q = p[list(dict.fromkeys([a, b, "em_const_1"]))].dropna(); s = q.index.get_level_values("seed").values
            x = (q[b] - q[a]).values; lo, hi = boot(x, s)
            y = (q[b] - q["em_const_1"]).values
            ylo, yhi = boot(y, s) if cl != "const" else (np.nan, np.nan)
            if cl not in ("const", "orc"): pv[cl] = wx(y)
            rows.append((cl, nm, q[a].mean(), q[b].mean(), x, lo, hi, y, ylo, yhi, len(q)))
        hp = holm(pv)
        for cl, nm, ma, mb, x, lo, hi, y, ylo, yhi, n in rows:
            vs = "--" if cl == "const" else f"{fd(y.mean())} [{fd(ylo)}, {fd(yhi)}]"
            L.append(f"{c} & {nm} & {ma:.3f} & {mb:.3f} & {fd(x.mean())} [{fd(lo)}, {fd(hi)}] & {vs} & {fp(hp[cl]) if cl in hp else '--'} \\\\")
        L.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\footnotesize $n={n}$ scenarios.}} \\")
        if c == 0.3: L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/ablation.tex", "w").write("\n".join(L))
    # onset accuracy / propensity error on hidden mules
    with open(f"{OUT}/ablation_diag.md", "w") as f:
        cols = [k for k in ["test_new_auprc", "hidden_auprc", "c_hat", "prior_err", "e_mae_hidden", "eT_mae_hidden", "brier_hidden", "ece_hidden", "ess_ratio", "w_q50", "w_q90", "w_q99", "w_max", "frac_floor"] if k in r]
        f.write(r[r.method.str.startswith(("em_", "cfix", "naive_ipw"))].groupby(["c", "method"])[cols].mean().round(4).to_markdown())
    # c sensitivity
    CS = [("em_haz_1", "estimated by EM"), ("cfix_1", "fixed at true $c$"), ("cfix_05", "fixed at $0.5c$"), ("cfix_2", "fixed at $2c$")]
    L = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
         r"$c$ & Reporting rate in \loda{} & $\hat c$ & $\hat\pi/\pi$ & Test AUPRC & Hidden AUPRC & Brier (hidden) & ECE (hidden) \\", r"\midrule"]
    for c in [0.3, 0.1]:
        g = r[r.c == c]
        for m, nm in CS:
            h = g[g.method == m]
            if len(h) == 0: continue
            L.append(f"{c} & {nm} & {h.c_hat.mean():.3f} & {h.prior_err.mean():.2f} & {h.test_new_auprc.mean():.3f} & {h.hidden_auprc.mean():.3f} & {h.brier_hidden.mean():.4f} & {h.ece_hidden.mean():.4f} \\\\")
        if c == 0.3: L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/csens.tex", "w").write("\n".join(L))
    # practical metrics at fixed alert budgets (operational cohort)
    PM = [("naive", "Naive PU"), ("bagging", "BaggingPU"), ("em_const_0", "SCAR-EM"), ("dfm", "DFM"), ("naive_ipw", "IPW-only LightGBM"),
          ("em_const_1", "SCAR-EM + IPW"), ("em_haz_1", "LODA-IPW"), ("oracle_ipw", "Oracle $e$+IPW (reference)")]
    L = [r"\begin{tabular}{@{}llccccccc@{}}", r"\toprule",
         r"$c$ & Method & AUPRC & P@100 & P@500 & P@1000 & R@1000 & R@1\% & Lift@1\% \\", r"\midrule"]
    for c in [0.3, 0.1]:
        g = r[r.c == c]
        for m, nm in PM:
            h = g[g.method == m]
            if len(h) == 0: continue
            L.append(f"{c} & {nm} & {h.test_all_auprc.mean():.3f} & {h['test_all_p@100'].mean():.3f} & {h['test_all_p@500'].mean():.3f} & {h['test_all_p@1000'].mean():.3f} & {h['test_all_rec@1000'].mean():.3f} & {h.test_all_r1.mean():.3f} & {h.test_all_lift1.mean():.1f} \\\\")
        prev = g.test_all_prev.mean(); nn = g.test_all_n.mean()
        L.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\footnotesize Operational test cohort: {nn:,.0f} accounts, prevalence {100 * prev:.2f}\%.}} \\")
        if c == 0.3: L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/practical.tex", "w").write("\n".join(L))
print("tables written:", sorted(os.listdir(OUT)))
