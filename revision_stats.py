"""Statistics for the ESWA revision, computed from the saved per-scenario results (no new training runs).
- paired differences with a seed-cluster bootstrap 95% CI (scenarios that share a seed share the graph draw,
  so seeds are resampled as blocks), exact two-sided Wilcoxon signed-rank p (raw) and Holm-adjusted p
- PaySim: oracle-filtered cohort (test_new: accounts with no illicit activity before T and not labeled) and the
  operational cohort (test_all: only accounts labeled at the cut-off removed), recall at a 1% alert budget
- per delay / mechanism breakdown, Elliptic tables, oracle reference for the bagging backbone, single LODA-auto pipeline
Usage: python revision_stats.py out.md"""
import os
RAW = os.environ.get("RAW", "results/raw"); TAB = os.environ.get("TAB", "results/tables")

import sys, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon

B = 10000
rng = np.random.default_rng(0)


def boot_ci(diff, seeds):
    us = np.unique(seeds); idx = {s: np.flatnonzero(seeds == s) for s in us}
    m = np.empty(B)
    for b in range(B):
        pick = rng.choice(us, len(us), replace=True)
        m[b] = np.mean(np.concatenate([diff[idx[s]] for s in pick]))
    return np.quantile(m, [0.025, 0.975])


def wx(x):
    x = np.asarray(x)
    if len(x) < 5 or not (x != 0).any(): return np.nan
    return wilcoxon(x, method="exact" if (x != 0).all() and len(np.unique(np.abs(x))) == len(x) else "auto").pvalue


def holm(p):
    k = [m for m in p if np.isfinite(p[m])]; srt = sorted(k, key=lambda m: p[m]); out, run = {}, 0
    for i, m in enumerate(srt):
        run = max(run, min(1, (len(srt) - i) * p[m])); out[m] = run
    return out


def block(p, ref, methods, seeds, names, fmt=".3f"):
    rows, praw = [], {}
    for m in methods:
        if m not in p or m == ref: continue
        q = p[[ref, m]].dropna()
        x = (q[ref] - q[m]).values; s = seeds[q.index]
        praw[m] = wx(x)
        lo, hi = boot_ci(x, s)
        rows.append([m, q[m].mean(), x.mean(), lo, hi, f"{int((x > 0).sum())}/{len(x)}", praw[m]])
    ph = holm({m: v for m, v in praw.items() if not m.startswith("oracle") and m != "bag_oracle"})
    lines = [f"| method | mean | {names[ref]} − method | 95% CI (seed bootstrap) | wins | p raw | p Holm |", "|---|---|---|---|---|---|---|"]
    lines.append(f"| **{names[ref]}** | {p[ref].mean():{fmt}} | | | | | |")
    for m, mu, dx, lo, hi, w, pr in rows:
        lines.append(f"| {names.get(m, m)} | {mu:{fmt}} | {dx:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {w} | {pr:.2g} | {'' if m not in ph else f'{ph[m]:.2g}'} |")
    return "\n".join(lines)


N = dict(naive="Naive PU", bagging="BaggingPU", nnpu="nnPU", scar="SCAR-EM", sar_em_bd="SAR-EM", dfm="DFM",
         dladf="DLA-DF", obsclock="Observed-clock EM", sign_nnpu="SIGN-nnPU", pugnn="PU-GNN", loda="LODA (no IPW)",
         loda_ipw="LODA-IPW", lodax_ipw="LODA-X-IPW", loda_auto="LODA-auto", bag_ipw="LODA-Bag", bag_ipw_neg="LODA-Bag+neg",
         oracle_ipw="Oracle e+IPW", bag_oracle="Oracle e (bagging)")
out = open(sys.argv[1], "w")
w = lambda s: out.write(s + "\n")

# ---------------------------------------------------------------- PaySim
fs = ([RAW + "/paysim1.csv", RAW + "/paysim2_illicit.csv"] + glob.glob(RAW + "/ipw_*.csv") + glob.glob(RAW + "/bl_*.csv")
      + glob.glob(RAW + "/r3_i*.csv") + glob.glob(RAW + "/r4_i*.csv") + glob.glob(RAW + "/r5_i*.csv"))
d = pd.concat([pd.read_csv(f) for f in fs]); d["mode"] = d["mode"].fillna("iid")
d = d[d["mean"] >= 5].drop_duplicates(["mode", "mean", "c", "seed", "method"])
aic = pd.concat([pd.read_csv(f) for f in glob.glob(RAW + "/aic_ps_*.csv")]).drop_duplicates(["mode", "mean", "c", "seed"])
K = ["mode", "mean", "c", "seed"]
aic = aic.set_index(K)
use_x = (aic.aic_aft < aic.aic_pooled - 2)
base_methods = ["naive", "bagging", "nnpu", "scar", "sar_em_bd", "dfm", "dladf", "obsclock", "sign_nnpu", "pugnn",
                "loda", "lodax_ipw", "loda_auto", "bag_ipw", "bag_ipw_neg", "oracle_ipw"]
w("# Revision statistics (from saved per-scenario results)\n")
w("Seeds are resampled as blocks (B = 10,000). p raw: exact two-sided Wilcoxon signed-rank where there are no ties/zeros. "
  "Holm family: all non-oracle comparisons in the block. Oracle rows are references.\n")
for met, label in [("test_new_auprc", "test AUPRC, oracle-filtered cohort (new accounts)"),
                   ("test_all_auprc", "test AUPRC, operational cohort (only accounts labeled at T removed)"),
                   ("test_all_r1", "recall at 1% alert budget, operational cohort"),
                   ("test_new_r1", "recall at 1% alert budget, oracle-filtered cohort"),
                   ("hidden_auprc", "hidden-mule AUPRC (training window)")]:
    w(f"\n## PaySim, {label}\n")
    for c in [0.3, 0.1]:
        p = d[d.c == c].pivot_table(index=K, columns="method", values=met)
        ux = use_x.reindex(p.index).fillna(False).values
        p["loda_auto"] = np.where(ux, p.lodax_ipw, p.loda_ipw)
        p = p.dropna(subset=["loda_ipw"])
        seeds = pd.Series(p.index.get_level_values("seed").values, index=p.index)
        w(f"\n### c = {c} ({len(p)} scenarios)\n")
        w(block(p, "loda_ipw", base_methods, seeds, N, ".4f"))
        if met == "test_new_auprc":
            w(f"\n### c = {c}, reference LODA-auto (single pre-specified pipeline)\n")
            w(block(p, "loda_auto", base_methods + ["loda_ipw"], seeds, N, ".4f"))

w("\n## PaySim, per mechanism and mean delay (test AUPRC, new accounts; mean over 5 seeds)\n")
w("| mechanism | mean delay (d) | c | SCAR-EM | DFM | LODA-IPW | LODA-auto | Oracle e+IPW | LODA-IPW − SCAR (wins) |")
w("|---|---|---|---|---|---|---|---|---|")
p = d.pivot_table(index=K, columns="method", values="test_new_auprc")
p["loda_auto"] = np.where(use_x.reindex(p.index).fillna(False).values, p.lodax_ipw, p.loda_ipw)
for (mo, mn, c), g in p.groupby(level=["mode", "mean", "c"]):
    x = g.loda_ipw - g.scar
    w(f"| {mo} | {mn:g} | {c} | {g.scar.mean():.4f} | {g.dfm.mean():.4f} | {g.loda_ipw.mean():.4f} | {g.loda_auto.mean():.4f} | {g.oracle_ipw.mean():.4f} | {x.mean():+.4f} ({(x > 0).sum()}/{len(x)}) |")

w("\n## PaySim, LODA-IPW diagnostics\n")
li = d[d.method == "loda_ipw"]
w(li.groupby("c")[["c_hat", "prior_hat", "prior_true", "lab_w_max", "e_spearman", "e_mae"]].mean().round(4).to_markdown())

# ---------------------------------------------------------------- Elliptic
el = pd.concat([pd.read_csv(f) for f in [RAW + "/ell_degree.csv", RAW + "/ell_iid.csv"]]); el = el[el["mean"] >= 10]
ea = pd.concat([pd.read_csv(f) for f in glob.glob(RAW + "/aic_ell_*.csv")]).drop_duplicates(K).set_index(K)
eux = (ea.aic_aft < ea.aic_pooled - 2)
emeth = ["naive", "bagging", "nnpu", "sign_nnpu", "pugnn", "scar", "sar_em_bd", "dfm", "dladf", "loda", "loda_ipw",
         "lodax_ipw", "loda_auto", "bag_ipw", "oracle_ipw", "bag_oracle"]
for met in ["test_auprc", "test_auprc_pre43", "test_r1", "hidden_auprc"]:
    for mo in ["degree", "iid"]:
        for c in [0.3, 0.1]:
            p = el[(el["mode"] == mo) & (el.c == c)].pivot_table(index=K, columns="method", values=met)
            p["loda_auto"] = np.where(eux.reindex(p.index).fillna(False).values, p.lodax_ipw, p.loda_ipw)
            seeds = pd.Series(p.index.get_level_values("seed").values, index=p.index)
            for ref in ["bag_ipw_neg", "loda_auto"]:
                w(f"\n## Elliptic {mo}, c = {c}, {met}, reference {N[ref]} ({len(p)} scenarios)\n")
                w(block(p, ref, emeth + (["bag_ipw_neg"] if ref != "bag_ipw_neg" else []), seeds, N))

w("\n## Oracle reference for both backbones (test AUPRC; Elliptic all steps, PaySim new accounts)\n")
w("| data | mechanism | c | BaggingPU | Oracle e (bagging) | LODA-Bag | LODA-Bag+neg | oracle − BaggingPU (wins) | LODA-Bag+neg − BaggingPU (wins) |")
w("|---|---|---|---|---|---|---|---|---|")
for name, dd, met in [("PaySim", d, "test_new_auprc"), ("Elliptic", el, "test_auprc")]:
    p = dd.pivot_table(index=K, columns="method", values=met).dropna(subset=["bag_oracle"])
    for (mo, c), g in p.groupby(level=["mode", "c"]):
        a, b = g.bag_oracle - g.bagging, g.bag_ipw_neg - g.bagging
        w(f"| {name} | {mo} | {c} | {g.bagging.mean():.3f} | {g.bag_oracle.mean():.3f} | {g.bag_ipw.mean():.3f} | {g.bag_ipw_neg.mean():.3f} | {a.mean():+.3f} ({(a > 0).sum()}/{len(a)}) | {b.mean():+.3f} ({(b > 0).sum()}/{len(b)}) |")
out.close()
print(open(sys.argv[1]).read()[:200])
