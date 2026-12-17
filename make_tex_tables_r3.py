"""LaTeX tables for the round-3 revision (R06 simple weighting controls and AFT ablation; R04 iteration traces).
Inputs: results/r3_ell_degree.csv, results/r3_ps_rec_{iid,illicit}.csv, results/r3_ps_iter_{iid,illicit}.csv and,
for the PaySim EM-type reference arms (CRN, identical across runs), results/p0_ps_*_c0.3.csv and p1_ps20_*_c0.3.csv.
Inference as in make_tex_tables_r2.py: the seed is the unit (scenario differences averaged within seed), exact
Wilcoxon and sign-flip tests on the seed means, seed-block bootstrap CI; Holm over the pre-specified R06 family.
Usage: python make_tex_tables_r3.py [RESULTS_DIR] [OUT_DIR]"""
import glob, json, os, sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon

R = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/tables_r3"
os.makedirs(OUT, exist_ok=True)
K = ["mode", "mean", "c", "seed"]; B = 10000


def boot(x, seeds, rs=0):
    rng = np.random.default_rng(rs); us = np.unique(seeds); ix = {s: np.flatnonzero(seeds == s) for s in us}
    m = np.array([np.mean(np.concatenate([x[ix[s]] for s in rng.choice(us, len(us))])) for _ in range(B)])
    return np.quantile(m, [.025, .975])


def wx(x):
    x = np.asarray(x)
    return np.nan if len(x) < 5 or not (x != 0).any() else wilcoxon(x).pvalue


_SF = {}
def signflip(d):
    d = np.asarray(d, float); n = len(d)
    if n < 2 or not (d != 0).any(): return np.nan
    if n not in _SF: _SF[n] = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(np.int8)
    return float((np.abs(_SF[n] @ d) >= abs(d.sum()) - 1e-12).mean())


def holm(p):
    k = sorted([m for m in p if np.isfinite(p[m])], key=lambda m: p[m]); out, run = {}, 0
    for i, m in enumerate(k):
        run = max(run, min(1, (len(k) - i) * p[m])); out[m] = run
    return out


def contrast(p, a, b):
    q = p[[a, b]].dropna(); s = q.index.get_level_values("seed").values; x = (q[a] - q[b]).values
    lo, hi = boot(x, s); ds = pd.Series(x).groupby(s).mean().values
    return dict(d=x.mean(), lo=lo, hi=hi, w=int((x > 0).sum()), n=len(x), p=wx(ds), p_sf=signflip(ds),
                ws=int((ds > 0).sum()), ns=len(ds))


def fp(p): return "--" if not np.isfinite(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")
def fd(x): return f"{x:+.3f}".replace("-", "$-$")


def load(pat):
    fs = sorted(glob.glob(f"{R}/{pat}"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None


NM = dict(em_const_0="SCAR-EM, no weights", em_const_1="SCAR-EM + truncated $\\hat F$ weights",
          em_const_u="SCAR-EM + untruncated $\\hat F$ weights",
          em_const_lin="SCAR-EM + linear recency", em_const_exp="SCAR-EM + exponential recency", em_const_rank="SCAR-EM + rank recency",
          bagging="BaggingPU, no weights", bag_w_t="BaggingPU + truncated $\\hat F$ weights", bag_w_u="BaggingPU + untruncated $\\hat F$ weights",
          bag_w_x="BaggingPU + AFT weights (truncated)", bag_w_xu="BaggingPU + AFT weights (untruncated)",
          bag_w_lin="BaggingPU + linear recency", bag_w_exp="BaggingPU + exponential recency", bag_w_rank="BaggingPU + rank recency",
          lodax_ipw="EM, AFT weights (truncated)", lodax_ipw_u="EM, AFT weights (untruncated)", scar="SCAR-EM, no weights")

blocks = []   # (label, pivot (AUPRC), diag table, rows [(method, reference or None)])
# ---------------------------------------------------------------- PaySim (c = 0.3, 20 seeds)
rec = load("r3_ps_rec_*.csv")
if rec is not None:
    rec = rec[rec.c == 0.3]
    old = load("p0_ps_*_c0.3.csv"); o20 = load("p1_ps20_*_c0.3.csv")
    old = pd.concat([x for x in [old, o20] if x is not None])
    old = old[old.method.isin(["em_const_0", "em_const_1", "em_const_u", "bagging", "bag_w_u"])]
    # bag_w_t is taken from the round-3 run (identical under CRN; checked below)
    chk = rec[rec.method == "bag_w_t"].set_index(K)["test_all_auprc"]
    ref = old.drop_duplicates(K + ["method"])
    prev = pd.concat([load("p0_ps_*_c0.3.csv"), o20 if o20 is not None else None])
    prev = prev[prev.method == "bag_w_t"].drop_duplicates(K).set_index(K)["test_all_auprc"]
    j = chk.to_frame("a").join(prev.to_frame("b"), how="inner")
    crn_note = f"PaySim bag_w_t round-3 vs stored: {len(j)} scenarios, max |diff| = {np.abs(j.a - j.b).max():.2e}" if len(j) else ""
    allp = pd.concat([rec, ref]).drop_duplicates(K + ["method"])
    piv = allp.pivot_table(index=K, columns="method", values="test_all_auprc")
    diag = pd.concat([rec, ref[ref.method.isin(["em_const_1", "em_const_u", "bag_w_u"])]]).groupby("method")[["ess_ratio", "w_max", "secs"]].mean()
    rows = [("em_const_0", None), ("em_const_u", None), ("em_const_1", None), ("em_const_lin", "em_const_1"), ("em_const_exp", "em_const_1"), ("em_const_rank", "em_const_1"),
            ("bagging", None), ("bag_w_u", None), ("bag_w_t", None), ("bag_w_lin", "bag_w_t"), ("bag_w_exp", "bag_w_t"), ("bag_w_rank", "bag_w_t")]
    blocks.append(("PaySim, $c=0.3$ (both mechanisms, mean delays 5 and 7 days)", piv, diag, rows, rec))
# ---------------------------------------------------------------- Elliptic degree (c = 0.3, 0.1; 20 seeds)
el = load("r3_ell_degree.csv")
if el is not None:
    for c in [0.3, 0.1]:
        e = el[el.c == c]
        if e.empty: continue
        piv = e.pivot_table(index=K, columns="method", values="test_auprc")
        diag = e.groupby("method")[["ess_ratio", "w_max", "secs"]].mean()
        rows = [("bagging", None), ("bag_w_u", None), ("bag_w_t", None), ("bag_w_xu", None), ("bag_w_x", None),
                ("bag_w_lin", "bag_w_x"), ("bag_w_exp", "bag_w_x"), ("bag_w_rank", "bag_w_x"), ("bag_w_x", "bag_w_xu"),
                ("scar", None), ("lodax_ipw_u", None), ("lodax_ipw", None), ("lodax_ipw", "lodax_ipw_u")]
        blocks.append((f"Elliptic degree, $c={c}$ (mean delays 10 and 17 steps)", piv, diag, rows, e))

res = {}
for lab, piv, diag, rows, _ in blocks:
    for m, r in rows:
        if r and m in piv and r in piv: res[(lab, m, r)] = contrast(piv, m, r)
hp = holm({k: v["p"] for k, v in res.items()}); hs = holm({k: v["p_sf"] for k, v in res.items()})
pd.DataFrame([dict(setting=k[0], a=k[1], b=k[2], **v, p_holm=hp.get(k, np.nan), p_holm_sf=hs.get(k, np.nan)) for k, v in res.items()]
             ).to_csv(f"{OUT}/r06_contrasts.csv", index=False)

L = [r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
     r"Weights & AUPRC & Reference & $\Delta$ [95\% CI] & Seed wins & $p_{\text{Holm}}$ & ESS ratio & Max.\ weight \\", r"\midrule"]
for i, (lab, piv, diag, rows, _) in enumerate(blocks):
    if i: L.append(r"\midrule")
    ns = piv.index.get_level_values("seed").nunique()
    L.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{lab}; {ns} seeds, {len(piv)} scenarios}}}} \\")
    for m, r in rows:
        if m not in piv: continue
        ess = f"{diag.loc[m, 'ess_ratio']:.2f}" if m in diag.index and np.isfinite(diag.loc[m, "ess_ratio"]) else ("1.00" if m in ("em_const_0", "bagging", "scar") else "--")
        wm = f"{diag.loc[m, 'w_max']:.1f}" if m in diag.index and np.isfinite(diag.loc[m, "w_max"]) else ("1.0" if m in ("em_const_0", "bagging", "scar") else "--")
        if r is None:
            L.append(f"{NM[m]} & {piv[m].mean():.3f} & & & & & {ess} & {wm} \\\\")
        elif (lab, m, r) in res:
            v = res[(lab, m, r)]; tag = "truncated $-$ untruncated AFT" if r in ("bag_w_xu", "lodax_ipw_u") else NM[m]
            short = {"em_const_1": "truncated", "bag_w_t": "truncated", "bag_w_x": "AFT", "bag_w_xu": "untrunc.\\ AFT", "lodax_ipw_u": "untrunc.\\ AFT"}[r]
            L.append(f"{tag} & {piv[m].mean():.3f} & {short} & {fd(v['d'])} [{fd(v['lo'])}, {fd(v['hi'])}] & {v['ws']}/{v['ns']} & {fp(hp[(lab, m, r)])} & {ess if r not in ('bag_w_xu','lodax_ipw_u') else ''} & {wm if r not in ('bag_w_xu','lodax_ipw_u') else ''} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{OUT}/recency.tex", "w").write("\n".join(L))

# runtimes and recency diagnostics for the text
with open(f"{OUT}/NOTES_r3.md", "w") as fh:
    if rec is not None and crn_note: fh.write(crn_note + "\n")
    for lab, piv, diag, rows, raw in blocks:
        fh.write(f"\n## {lab}\n")
        fh.write(diag.round(3).to_string() + "\n")
        for col in ("w_scale", "w_spearman_trunc", "w_spearman_aft", "ess_target"):
            if col in raw: fh.write(f"{col}: " + raw.groupby("method")[col].median().dropna().round(3).to_string().replace("\n", "; ") + "\n")
    fh.write(f"\nR06 family: {len(res)} contrasts, Holm over all.\n")

# ---------------------------------------------------------------- R04: iteration traces (PaySim c = 0.3, 5 seeds)
N_TRAIN_PS = 286915
it = load("r3_ps_iter_*.csv")
if it is not None:
    it = it.copy(); it["base"] = it.method.str.split("@").str[0]; it["tag"] = it.method.str.split("@").str[1]
    nm = {"em_haz_1": "LODA-IPW", "em_const_0": "SCAR-EM"}
    L = [r"\begin{tabular}{@{}llcccccccc@{}}", r"\toprule",
         r"Method & Iterations & $n$ & Test AUPRC & $\hat c$ & $\hat\pi/\pi$ & Mean $|\Delta \hat f|$ & Rel.\ $\Delta\hat c$ & Rank corr. & Hidden AUPRC \\", r"\midrule"]
    for b in ["em_haz_1", "em_const_0"]:
        x = it[it.base == b]
        if x.empty: continue
        for t in sorted([t for t in x.tag.unique() if t.startswith("ck=")], key=lambda t: int(t[3:])) + ["stop"]:
            y = x[x.tag == t]
            if y.empty: continue
            last = [json.loads(s)[-1] for s in y.trace]
            df_ = np.mean([h.get("df", np.nan) for h in last]); dc = np.mean([h.get("dc_rel", np.nan) for h in last])
            rc = np.mean([h.get("rank_corr", np.nan) for h in last])
            pr = np.mean([h["prior"] for h in last]) / (y.n_mules / N_TRAIN_PS).mean()   # PaySim: 286,915 training accounts
            if t != "stop": lab = f"{int(t[3:])}"
            else:   # the rule is met when two consecutive iterations are calm; otherwise stop_it = maximum (64)
                calm = lambda h: h.get("df", 1) < 1e-3 and h.get("dc_rel", 1) < 1e-2
                met = sum(len(H) > 2 and calm(H[-1]) and calm(H[-2]) for H in (json.loads(s) for s in y.trace))
                lab = (f"rule met in {met}/{len(y)} runs (median {int(y.stop_it.median())})" if met else
                       f"rule not met by {int(y.stop_it.max())} (= {int(y.stop_it.max())})")
            L.append(f"{nm[b]} & {lab} & {len(y)} & {y.test_all_auprc.mean():.3f} & {y.c_hat.mean():.3f} & "
                     f"{'--' if not np.isfinite(pr) else f'{pr:.2f}'} & {df_:.4f} & {dc:.3f} & {rc:.3f} & {y.hidden_auprc.mean():.3f} \\\\")
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"; L.append(r"\end{tabular}")
    open(f"{OUT}/trace.tex", "w").write("\n".join(L))
print(open(f"{OUT}/NOTES_r3.md").read())
