"""LaTeX tables for the round-2 revision, computed from the RNG_PROTOCOL=2 per-scenario CSVs
(results/p0_*.csv, results/p1_*.csv). Operational cohort (test_all_auprc) is the primary PaySim/AMLworld metric.
Usage: python make_tex_tables_r2.py [RESULTS_DIR] [OUT_DIR]   (missing P1 files are skipped)."""
import glob, os, sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon

R = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/tables_r2"
os.makedirs(OUT, exist_ok=True)
K = ["mode", "mean", "c", "seed"]; B = 10000
PM = "test_all_auprc"


def boot(x, seeds, rs=0):
    rng = np.random.default_rng(rs); us = np.unique(seeds); ix = {s: np.flatnonzero(seeds == s) for s in us}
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


def load(pat, mode_from_name=None):
    fs = sorted(glob.glob(f"{R}/{pat}"))
    if not fs: return None
    fr = []
    for f in fs:
        d = pd.read_csv(f)
        if "mode" not in d or d["mode"].isna().all():
            d["mode"] = mode_from_name(f) if mode_from_name else "iid"
        fr.append(d)
    return pd.concat(fr, ignore_index=True)


_SF = {}
def signflip(d):
    """Exact two-sided sign-flip permutation p-value of the mean of d (assumes symmetry of the seed-level
    differences under H0); enumerates all 2^n sign vectors for n <= 20."""
    d = np.asarray(d, float); n = len(d)
    if n < 2 or not (d != 0).any(): return np.nan
    if n not in _SF: _SF[n] = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(np.int8)
    st = np.abs(_SF[n] @ d); return float((st >= abs(d.sum()) - 1e-12).mean())


def contrast(p, a, b):
    """Round 3 (R02): the inference unit is the seed. Scenario differences are averaged within each seed over its
    conditions (equal weights: delay mechanisms x mean delays); the exact Wilcoxon signed-rank test and an exact
    sign-flip permutation test are applied to the seed means. The CI is a seed-block bootstrap of the overall mean."""
    q = p[[a, b]].dropna(); s = q.index.get_level_values("seed").values; x = (q[a] - q[b]).values
    lo, hi = boot(x, s)
    ds = pd.Series(x).groupby(s).mean().values
    return dict(d=x.mean(), lo=lo, hi=hi, w=int((x > 0).sum()), n=len(x), p=wx(ds), p_sf=signflip(ds),
                ws=int((ds > 0).sum()), ns=len(ds), p_scen=wx(x))


def add_auto(p, aic):
    """LODA-auto: covariate (AFT) delay model if its AIC beats the pooled model by > 2, else pooled."""
    a = aic.reindex(p.index)
    use = (a.aic_aft < a.aic_pooled - 2).fillna(False).values
    p["loda_auto"] = np.where(use, p["lodax_ipw"], p["loda_ipw"])
    return p


NAMES = dict(naive="Naive PU", bagging="BaggingPU", nnpu="nnPU", scar="SCAR-EM", em_const_0="SCAR-EM", sar_em_bd="SAR-EM",
             dfm="DFM", dladf="DLA-DF", sign_nnpu="SIGN-nnPU", loda="LODA (no weights)", em_haz_0="LODA (no weights)",
             loda_ipw="LODA-IPW", em_haz_1="LODA-IPW", lodax_ipw="LODA-X-IPW", loda_auto="LODA-auto",
             em_const_1="SCAR-EM + truncated IPW", naive_ipw="IPW-only LightGBM",
             bag_w_t="LODA-Bag (truncated $\\hat F$)", bag_ipw="LODA-Bag (latent-onset $e$)", bag_ipw_neg="LODA-Bag+neg",
             bag_w_x="LODA-Bag (AFT delay)", oracle_ipw="Oracle $e$+IPW (reference)", bag_oracle="Oracle $e$ BaggingPU (reference)",
             bag_w_o="BaggingPU + oracle $F$ (reference)",
             bag_w_u="BaggingPU + untruncated $\\hat F$", em_const_u="SCAR-EM + untruncated IPW")
notes = []

# ============================================================ PaySim main table (P0, 5 seeds, all methods)
ps = load("p0_ps_*_c*.csv")
if ps is not None:
    ps = ps.drop_duplicates(K + ["method"])
    ps["method"] = ps["method"].replace({"em_haz_1": "loda_ipw", "em_haz_0": "loda"})
    aic = ps.drop_duplicates(K).set_index(K)[["aic_aft", "aic_pooled"]]
    BASE = ["naive", "bagging", "nnpu", "em_const_0", "sar_em_bd", "dfm", "dladf", "sign_nnpu"]
    PROP = ["loda_ipw", "lodax_ipw", "loda_auto", "bag_w_t", "bag_ipw", "bag_ipw_neg"]
    L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"Method & AUPRC & \multicolumn{3}{c}{LODA-IPW $-$ method} \\", r"\cmidrule(lr){3-5}",
         r" & mean $\pm$ s.d. & $\Delta$ [95\% CI] & Scenario wins & Seed wins \\", r"\midrule"]
    for c in [0.3, 0.1]:
        p = add_auto(ps[ps.c == c].pivot_table(index=K, columns="method", values=PM), aic)
        res = {m: contrast(p, "loda_ipw", m) for m in BASE + PROP + ["oracle_ipw"] if m in p and m != "loda_ipw"}
        h = holm({m: r["p"] for m, r in res.items() if m in BASE})
        L.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{Reporting rate $c={c}$ ({len(p)} scenarios)}}}} \\")
        for m in BASE + PROP + ["oracle_ipw"]:
            if m not in p: continue
            if m in ("loda_ipw", "oracle_ipw"): L.append(r"\addlinespace")
            nm = rf"\textbf{{{NAMES[m]}}}" if m == "loda_ipw" else NAMES[m]
            r = res.get(m)
            cc = " & & " if r is None else f"{fd(r['d'])} [{fd(r['lo'])}, {fd(r['hi'])}] & {r['w']}/{r['n']} & {r['ws']}/{r['ns']}"
            L.append(f"{nm} & {p[m].mean():.3f} $\\pm$ {p[m].std():.3f} & {cc} \\\\")
        if c == 0.3: L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/paysim.tex", "w").write("\n".join(L))

    # ------------------------------------------------ onset x weights ablation (P0)
    ABL = [("const", "constant ($e=c$, SCAR)"), ("obs", "observed clock (first activity)"), ("unif", "uniform latent onset"),
           ("haz", "hazard latent onset (\\loda{})"), ("orc", "true onset (reference)")]
    ab = ps.copy(); ab["method"] = ab["method"].replace({"loda_ipw": "em_haz_1", "loda": "em_haz_0"})
    L = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
         r"$c$ & Onset model & AUPRC, no weights & AUPRC, weights & Weight effect [95\% CI] & vs.\ constant+weights [95\% CI] & Scen.\ wins \\", r"\midrule"]
    for c in [0.3, 0.1]:
        p = ab[ab.c == c].pivot_table(index=K, columns="method", values=PM)
        rows, pv = [], {}
        for cl, nm in ABL:
            a, b = f"em_{cl}_0", f"em_{cl}_1"
            if a not in p or b not in p: continue
            x = contrast(p, b, a); y = contrast(p, b, "em_const_1") if cl != "const" else None
            if cl not in ("const", "orc"): pv[cl] = y["p"]
            rows.append((cl, nm, p[a].mean(), p[b].mean(), x, y))
        hp = holm(pv)
        for cl, nm, ma, mb, x, y in rows:
            vs = "--" if y is None else f"{fd(y['d'])} [{fd(y['lo'])}, {fd(y['hi'])}]"
            L.append(f"{c} & {nm} & {ma:.3f} & {mb:.3f} & {fd(x['d'])} [{fd(x['lo'])}, {fd(x['hi'])}] & {vs} & {'--' if y is None else str(y['w']) + '/' + str(y['n'])} \\\\")
        L.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\footnotesize $n={len(p)}$ scenarios.}} \\")
        if c == 0.3: L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/ablation.tex", "w").write("\n".join(L))

    # ------------------------------------------------ c sensitivity (P0)
    CS = [("em_haz_1", "estimated by EM"), ("cfix_1", "fixed at true $c$"), ("cfix_05", "fixed at $0.5c$"), ("cfix_2", "fixed at $2c$")]
    L = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
         r"$c$ & Reporting rate in \loda{} & $\hat c$ & $\hat\pi/\pi$ & Test AUPRC & Hidden AUPRC & Brier (hidden) & ECE (hidden) \\", r"\midrule"]
    for c in [0.3, 0.1]:
        g = ab[ab.c == c]
        for m, nm in CS:
            h_ = g[g.method == m]
            if len(h_) == 0: continue
            L.append(f"{c} & {nm} & {h_.c_hat.mean():.3f} & {h_.prior_err.mean():.2f} & {h_[PM].mean():.3f} & {h_.hidden_auprc.mean():.3f} & {h_.brier_hidden.mean():.4f} & {h_.ece_hidden.mean():.4f} \\\\")
        if c == 0.3: L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/csens.tex", "w").write("\n".join(L))

    # ------------------------------------------------ practical metrics (P0)
    PR = [("naive", "Naive PU"), ("bagging", "BaggingPU"), ("em_const_0", "SCAR-EM"), ("dfm", "DFM"), ("naive_ipw", "IPW-only LightGBM"),
          ("em_const_1", "SCAR-EM + IPW"), ("em_haz_1", "LODA-IPW"), ("bag_w_t", "LODA-Bag (truncated $\\hat F$)"),
          ("oracle_ipw", "Oracle $e$+IPW (reference)")]
    L = [r"\begin{tabular}{@{}llccccccc@{}}", r"\toprule",
         r"$c$ & Method & AUPRC & P@100 & P@500 & P@1000 & R@1000 & R@1\% & Lift@1\% \\", r"\midrule"]
    for c in [0.3, 0.1]:
        g = ab[ab.c == c]
        for m, nm in PR:
            h_ = g[g.method == m]
            if len(h_) == 0: continue
            L.append(f"{c} & {nm} & {h_.test_all_auprc.mean():.3f} & {h_['test_all_p@100'].mean():.3f} & {h_['test_all_p@500'].mean():.3f} & {h_['test_all_p@1000'].mean():.3f} & {h_['test_all_rec@1000'].mean():.3f} & {h_.test_all_r1.mean():.3f} & {h_.test_all_lift1.mean():.1f} \\\\")
        L.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\footnotesize Operational test cohort: {g.test_all_n.mean():,.0f} accounts, prevalence {100 * g.test_all_prev.mean():.2f}\%.}} \\")
        if c == 0.3: L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/practical.tex", "w").write("\n".join(L))

# ============================================================ weight types (P0-04): untruncated / truncated / oracle F
el0 = load("p0_ell_*.csv")
L = [r"\begin{tabular}{@{}lllcccccc@{}}", r"\toprule",
     r"Data, mechanism & $c$ & Backbone & No weights & Untruncated $\hat F$ & Truncated $\hat F$ & Oracle $F$ & AFT delay & Trunc.\ $-$ untrunc.\ [95\% CI] (wins) \\",
     r"\midrule"]
wrows = []
if ps is not None:
    for mo, lab in [("iid", "PaySim, iid"), ("illicit", "PaySim, illicit-count")]:
        for c in [0.3, 0.1]:
            p = ab[(ab["mode"] == mo) & (ab.c == c)].pivot_table(index=K, columns="method", values=PM)
            wrows.append((lab, c, "EM (constant onset)", p, "em_const_0", "em_const_u", "em_const_1", "em_const_o", None))
            wrows.append((lab, c, "EM (hazard onset)", p, "em_haz_0", "em_haz_u", "em_haz_1", "em_haz_o", "lodax_ipw"))
            wrows.append((lab, c, "BaggingPU", p, "bagging", "bag_w_u", "bag_w_t", "bag_w_o", None))
if el0 is not None:
    for mo, lab in [("degree", "Elliptic, degree"), ("iid", "Elliptic, iid")]:
        for c in [0.3, 0.1]:
            p = el0[(el0["mode"] == mo) & (el0.c == c)].pivot_table(index=K, columns="method", values="test_auprc")
            wrows.append((lab, c, "EM (observed onset)", p, "scar", "ipw_u", "loda_ipw", "ipw_o", "lodax_ipw"))
            wrows.append((lab, c, "BaggingPU", p, "bagging", "bag_w_u", "bag_w_t", "bag_w_o", "bag_w_x"))
for lab, c, bb, p, m0, mu, mt, mo_, mx in wrows:
    if mt not in p or mu not in p: continue
    r = contrast(p, mt, mu)
    v = lambda m: "--" if (m is None or m not in p) else f"{p[m].mean():.3f}"
    L.append(f"{lab} & {c} & {bb} & {v(m0)} & {v(mu)} & {v(mt)} & {v(mo_)} & {v(mx)} & {fd(r['d'])} [{fd(r['lo'])}, {fd(r['hi'])}] ({r['w']}/{r['n']}) \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
if wrows: open(f"{OUT}/weights.tex", "w").write("\n".join(L))

# ============================================================ Elliptic (P0 seeds 0-4 + P1 seeds 5-19)
el1 = load("p1_ell20_*.csv")
el = pd.concat([x for x in [el0, el1] if x is not None]).drop_duplicates(K + ["method"]) if el0 is not None else None
if el is not None:
    eaic = el.drop_duplicates(K).set_index(K)[["aic_aft", "aic_pooled"]]
    EB = ["naive", "bagging", "nnpu", "sign_nnpu", "scar", "sar_em_bd", "dfm", "dladf"]
    EP = ["loda_ipw", "lodax_ipw", "loda_auto", "bag_w_t", "bag_w_x", "bag_ipw", "bag_ipw_neg"]
    cells = [("degree", 0.3), ("degree", 0.1), ("iid", 0.3), ("iid", 0.1)]
    P = {k: add_auto(el[(el["mode"] == k[0]) & (el.c == k[1])].pivot_table(index=K, columns="method", values="test_auprc"), eaic) for k in cells}
    L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r" & \multicolumn{2}{c}{Degree mechanism} & \multicolumn{2}{c}{iid mechanism} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Method & $c=0.3$ & $c=0.1$ & $c=0.3$ & $c=0.1$ \\", r"\midrule"]
    best = {k: max(P[k][m].mean() for m in EB + EP if m in P[k]) for k in cells}
    for m in EB + EP + ["oracle_ipw", "bag_oracle"]:
        if m in ("loda_ipw", "oracle_ipw"): L.append(r"\midrule")
        row = []
        for k in cells:
            if m not in P[k]: row.append("--"); continue
            v = P[k][m].dropna(); s = f"{v.mean():.3f} $\\pm$ {v.std():.3f}" + ("" if len(v) >= 30 else f"$^{{{len(v)}}}$")
            row.append(rf"\textbf{{{s}}}" if abs(v.mean() - best[k]) < 1e-12 else s)
        L.append(f"{NAMES[m]} & " + " & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/elliptic.tex", "w").write("\n".join(L))
    n_full = {k: int(P[k]["bagging"].notna().sum()) for k in cells}
    notes.append(f"Elliptic scenarios per cell (primary methods): {n_full}; superscript = n when fewer (P0-only methods, 5 seeds x 2 means = 10).")

# ============================================================ primary contrasts with 20 seeds (PaySim + Elliptic)
PRI_PS = [("loda_ipw", "em_const_0"), ("loda_ipw", "dfm"), ("loda_auto", "em_const_0"), ("loda_auto", "dfm"),
          ("bag_w_t", "bagging"), ("bag_w_t", "bag_w_u"), ("em_const_1", "em_const_u")]
PRI_EL = [("loda_auto", "scar"), ("loda_auto", "dfm"), ("bag_w_x", "bagging"), ("bag_w_t", "bagging"), ("bag_w_t", "bag_w_u")]
L = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
     r"Setting & Contrast & Seeds / scen. & $\Delta$ AUPRC [95\% CI] & Seed wins & Scen.\ wins & $p_{\text{Holm}}$ (Wilcoxon) & $p_{\text{Holm}}$ (sign-flip) \\", r"\midrule"]
ps20 = load("p1_ps20_*.csv")
blocks = []
if ps is not None:
    allps = pd.concat([x for x in [ps, ps20] if x is not None]); allps["method"] = allps["method"].replace({"em_haz_1": "loda_ipw"})
    allps = allps.drop_duplicates(K + ["method"]); aic2 = allps.drop_duplicates(K).set_index(K)[["aic_aft", "aic_pooled"]]
    for c in [0.3, 0.1]:
        p = add_auto(allps[allps.c == c].pivot_table(index=K, columns="method", values=PM), aic2)
        blocks.append((f"PaySim, $c={c}$", p, PRI_PS))
if el is not None:
    for mo in ["degree", "iid"]:
        for c in [0.3, 0.1]:
            blocks.append((f"Elliptic {mo}, $c={c}$", P[(mo, c)], PRI_EL))
allp = {}
res = []
for lab, p, pri in blocks:
    for a, b in pri:
        if a in p and b in p:
            r = contrast(p, a, b); res.append((lab, a, b, r)); allp[(lab, a, b)] = r["p"]
hp = holm(allp); hps = holm({k: r["p_sf"] for (lab, a, b, r) in res for k in [(lab, a, b)]})
pd.DataFrame([dict(setting=lab, a=a, b=b, **{k: v for k, v in r.items()}, p_holm=hp[(lab, a, b)], p_holm_sf=hps[(lab, a, b)])
              for lab, a, b, r in res]).to_csv(f"{OUT}/primary_contrasts.csv", index=False)
for i, (lab, a, b, r) in enumerate(res):
    if i and res[i - 1][0] != lab: L.append(r"\addlinespace")
    L.append(f"{lab} & {NAMES.get(a, a)} $-$ {NAMES.get(b, b)} & {r['ns']} / {r['n']} & {fd(r['d'])} [{fd(r['lo'])}, {fd(r['hi'])}] & {r['ws']}/{r['ns']} & {r['w']}/{r['n']} & {fp(hp[(lab, a, b)])} & {fp(hps[(lab, a, b)])} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
if res: open(f"{OUT}/primary.tex", "w").write("\n".join(L))
notes.append(f"Primary contrasts: {len(res)} tests, Holm over all of them.")

# ============================================================ AMLworld core grid (P1)
aml = load("p1_aml_*.csv", mode_from_name=lambda f: f.split("_")[-1].replace(".csv", ""))
if aml is not None:
    aml["data"] = aml["__f"] if "__f" in aml else None
    fr = []
    for f in sorted(glob.glob(f"{R}/p1_aml_*.csv")):
        d = pd.read_csv(f); d["data"] = "HI-Small" if "_hi_" in f else "LI-Small"; fr.append(d)
    aml = pd.concat(fr).drop_duplicates(["data"] + K + ["method"])
    L = [r"\begin{tabular}{@{}llccccccc@{}}", r"\toprule",
         r"Data & Delay & Mean delay (d) & $c$ & $n$ & SCAR-EM & LODA-IPW $-$ SCAR [95\% CI] & Oracle $-$ SCAR [95\% CI] & LODA-Bag $-$ BaggingPU [95\% CI] \\", r"\midrule"]
    for (da, mo, mn, c), g in aml.groupby(["data", "mode", "mean", "c"]):
        p = g.pivot_table(index=K, columns="method", values=PM)
        if "em_haz_1" not in p or "em_const_0" not in p: continue
        a = contrast(p, "em_haz_1", "em_const_0"); o = contrast(p, "oracle_ipw", "em_const_0") if "oracle_ipw" in p else None
        bb = contrast(p, "bag_w_t", "bagging") if "bag_w_t" in p and "bagging" in p else None
        f3 = lambda r: "--" if r is None else f"{fd(r['d'])} [{fd(r['lo'])}, {fd(r['hi'])}]"
        L.append(f"{da} & {mo} & {mn:g} & {c} & {len(p)} & {p.em_const_0.mean():.3f} & {f3(a)} & {f3(o)} & {f3(bb)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/aml.tex", "w").write("\n".join(L))

# ============================================================ floor / iteration sensitivity (P1)
st = load("p1_stab_*.csv")
if st is not None and ps is not None:
    base = ab[(ab.c == 0.3) & ab.method.isin(["em_haz_1", "bag_w_t", "em_const_0"])].copy()
    st = pd.concat([st, base]).drop_duplicates(K + ["method"])
    g = st.groupby("method").agg(auprc=(PM, "mean"), sd=(PM, "std"), n=(PM, "size"), ess=("ess_ratio", "mean"), wmax=("w_max", "mean"))
    L = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule", r"Variant & $n$ & AUPRC (mean $\pm$ s.d.) & ESS ratio & Max weight \\", r"\midrule"]
    def _lab(m):
        b, _, o = m.partition("@"); nm = NAMES.get(b, b)
        if not o: return f"{nm}, default (floor 0.05, 4 iterations)"
        k, v = o.split("=")
        return f"{nm}, floor " + ("$10^{-6}$" if float(v) < 1e-4 else f"{float(v):g}") if k == "floor" else f"{nm}, {v} iteration" + ("s" if v != "1" else "")
    g = g.loc[sorted(g.index, key=lambda m: (m.split("@")[0], m.split("@")[1].split("=")[0] if "@" in m else "", float(m.split("=")[1]) if "=" in m else 4))]
    for m, r in g.iterrows():
        L.append(f"{_lab(m)} & {int(r.n)} & {r.auprc:.3f} $\\pm$ {r.sd:.3f} & {r.ess:.2f} & {r.wmax:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/stability.tex", "w").write("\n".join(L))

# ============================================================ retrospective oracle comparison (all data sets)
def _f3(r): return "--" if r is None else f"{fd(r['d'])} [{fd(r['lo'])}, {fd(r['hi'])}]"
def _c(p, a, b): return contrast(p, a, b) if (a in p and b in p and p[[a, b]].dropna().shape[0] > 2) else None
HR = [r"\begin{tabular}{@{}lllccccc@{}}", r"\toprule",
      r" & & & \multicolumn{2}{c}{EM-type backbone (vs.\ SCAR-EM)} & \multicolumn{2}{c}{Bagging backbone (vs.\ BaggingPU)} \\",
      r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
      r"Data & Delay & $c$ & Oracle & \loda{} & Oracle & \loda{} & $n$ \\", r"\midrule"]
rows = []
if ps is not None:
    for mo in ["iid", "illicit"]:
        for c in [0.3, 0.1]:
            p = allps[(allps.c == c) & (allps["mode"] == mo)].pivot_table(index=K, columns="method", values=PM)
            rows.append(("PaySim", "illicit-count" if mo == "illicit" else "iid", c, _c(p, "oracle_ipw", "em_const_0"), _c(p, "loda_ipw", "em_const_0"),
                         _c(p, "bag_w_o", "bagging"), _c(p, "bag_w_t", "bagging"), int(p["em_const_0"].notna().sum())))
if el is not None:
    for mo in ["degree", "iid"]:
        for c in [0.3, 0.1]:
            p = P[(mo, c)]
            rows.append(("Elliptic", mo, c, _c(p, "oracle_ipw", "scar"), _c(p, "loda_auto", "scar"),
                         _c(p, "bag_oracle", "bagging"), _c(p, "bag_w_x", "bagging"), int(p["scar"].notna().sum())))
if aml is not None:
    for da in ["HI-Small", "LI-Small"]:
        for mo in ["iid", "activity"]:
            for c in [0.3, 0.1]:
                p = aml[(aml.data == da) & (aml["mode"] == mo) & (aml.c == c)].pivot_table(index=K, columns="method", values=PM)
                if len(p): rows.append((da, mo, c, _c(p, "oracle_ipw", "em_const_0"), _c(p, "em_haz_1", "em_const_0"), None, _c(p, "bag_w_t", "bagging"), len(p)))
prev = None
for r in rows:
    if prev and prev != r[0]: HR.append(r"\addlinespace")
    prev = r[0]
    HR.append(f"{r[0]} & {r[1]} & {r[2]} & {_f3(r[3])} & {_f3(r[4])} & {_f3(r[5])} & {_f3(r[6])} & {r[7]} \\\\")
HR += [r"\bottomrule", r"\end{tabular}"]
if rows: open(f"{OUT}/headroom.tex", "w").write("\n".join(HR))
notes.append("headroom.tex: PaySim/AML EM LODA = LODA-IPW (hazard onset), Elliptic EM LODA = LODA-auto; Bagging LODA = truncated weights (PaySim, AML) or AFT weights (Elliptic); bagging oracle only in 5-seed P0 runs (PaySim, Elliptic).")

# ============================================================ R08: paired CIs of alert-budget metrics (20 seeds, PaySim)
if ps is not None:
    PRM = [("test_all_p@100", "P@100"), ("test_all_p@500", "P@500"), ("test_all_r1", "R@1\\%")]
    L = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
         r"$c$ & Contrast & Metric & Reference & $\Delta$ [95\% CI] & Seed wins & $p$ (Wilcoxon, seeds) \\", r"\midrule"]
    for c in [0.3, 0.1]:
        for ref in ["em_const_0", "dfm"]:
            for col, nm in PRM:
                p = allps[allps.c == c].pivot_table(index=K, columns="method", values=col)
                if "loda_ipw" not in p or ref not in p: continue
                r = contrast(p, "loda_ipw", ref)
                L.append(f"{c} & LODA-IPW $-$ {NAMES[ref]} & {nm} & {p[ref].mean():.3f} & {fd(r['d'])} [{fd(r['lo'])}, {fd(r['hi'])}] & {r['ws']}/{r['ns']} & {fp(r['p'])} \\\\")
        if c == 0.3: L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/practical_ci.tex", "w").write("\n".join(L))

open(f"{OUT}/NOTES.md", "w").write("\n".join(notes) + "\n")
print("tables written:", sorted(os.listdir(OUT)))
