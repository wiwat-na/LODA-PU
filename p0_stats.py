"""Summarise P0 PaySim results (RNG_PROTOCOL=2). Paired contrasts per c, pooled over
delay mode x mean x seed; seed-block bootstrap CI; Wilcoxon + Holm over primary contrasts."""
import glob, sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
R = sys.argv[1] if len(sys.argv) > 1 else "results"
COL = sys.argv[2] if len(sys.argv) > 2 else "test_all_auprc"
fr = []
for f in sorted(glob.glob(f"{R}/p0_ps_*_c*.csv")):
    d = pd.read_csv(f); d["mode"] = f.split("p0_ps_")[1].split("_c")[0]; fr.append(d)
d = pd.concat(fr)
PRIMARY = [("em_haz_1", "scar_em"), ("em_haz_1", "dfm"), ("em_haz_1", "sar_em_bd"),
           ("em_const_1", "em_const_0"), ("em_const_1", "em_const_u"),
           ("bag_w_t", "bagging"), ("bag_w_t", "bag_w_u")]
SECOND = [("em_haz_1", "em_const_1"), ("em_const_o", "em_const_1"), ("oracle_ipw", "em_const_0"),
          ("lodax_ipw", "em_haz_1"), ("em_haz_1", "bag_w_t")]
# SCAR-EM in the PaySim runner = em_const_0 (constant onset, no weights)
d["method"] = d["method"].replace({})
rng = np.random.default_rng(0)
def boot(x, seeds, B=2000):
    us = np.unique(seeds); m = []
    for _ in range(B):
        s = rng.choice(us, len(us)); m.append(np.concatenate([x[seeds == k] for k in s]).mean())
    return np.percentile(m, [2.5, 97.5])
out = [f"# P0 PaySim summary ({COL}; RNG_PROTOCOL=2; iid+illicit x mean 5/7 x seeds 0-4 = 20 scenarios per c)", ""]
for c in sorted(d.c.unique(), reverse=True):
    p = d[d.c == c].pivot_table(index=["mode", "mean", "seed"], columns="method", values=COL)
    seeds = p.index.get_level_values("seed").values
    out += [f"## c = {c}", "", "| contrast | mean diff | 95% CI (seed-block) | wins | raw p | Holm p |", "|---|---|---|---|---|---|"]
    rows = []
    for a, b in PRIMARY + SECOND:
        b2 = "em_const_0" if b == "scar_em" else b
        x = (p[a] - p[b2]).values
        rows.append((a, b, x.mean(), boot(x, seeds), (x > 0).sum(), len(x), wilcoxon(x).pvalue, (a, b) in PRIMARY))
    pr = [r for r in rows if r[7]]; k = len(pr)
    order = np.argsort([r[6] for r in pr]); holm = {}; run = 0
    for i, j in enumerate(order):
        run = max(run, min(1, (k - i) * pr[j][6])); holm[pr[j][:2]] = run
    for a, b, m, ci, w, n, pv, prim in rows:
        out.append(f"| {a} - {b} | {m:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | {w}/{n} | {pv:.3g} | {holm[(a,b)]:.3g} |" if prim else
                   f"| {a} - {b} (secondary) | {m:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | {w}/{n} | {pv:.3g} | - |")
    out += ["", "Mean per method:", "", p.mean().sort_values(ascending=False).round(4).to_frame(COL).to_markdown(), ""]
print("\n".join(out))
