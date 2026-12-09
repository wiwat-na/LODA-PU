"""Summarise grid results: mean +- sd over seeds per (mean delay, c, method), paired Wilcoxon of LODA vs each baseline.
Usage: python summarize.py <grid.csv> <out.md>"""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
d = pd.read_csv(sys.argv[1]); out = open(sys.argv[2], "w")
ORDER = ["naive", "scar", "dfm", "obsclock", "loda", "loda_cknown", "oracle_onset", "oracle_e"]
MET = ["hidden_auprc", "hidden_r1", "test_new_auprc", "test_new_r1", "test_all_auprc", "e_mae", "e_spearman", "c_hat", "prior_hat"]
def w(s): out.write(s + "\n")
w(f"# LODA-PU, AMLworld HI-Small, first grid\n\nScenarios: {d.groupby(['mean','c','seed']).ngroups}; seeds per cell: {d.seed.nunique()}\n")
for (m, c), g in d.groupby(["mean", "c"]):
    w(f"\n## mean delay {m} d, c = {c}\n")
    sc = g.drop_duplicates(["seed"])
    w(f"mules {sc.n_mules.mean():.0f}, labeled {sc.n_labeled.mean():.0f}, hidden share {sc.frac_hidden.mean():.3f}; "
      f"F median est {sc.F_median.mean():.3f} (true {sc.F_true_median.mean():.3f}, naive {sc.F_naive_median.mean():.3f}); "
      f"KS corrected {sc.F_ks.mean():.3f} vs naive {sc.F_naive_ks.mean():.3f}; onset slot acc {sc.onset_slot_acc.mean():.3f}, MAE {sc.onset_slot_mae.mean():.2f} slots\n")
    t = g.groupby("method")[MET].agg(lambda x: f"{x.mean():.4f} ± {x.std():.4f}" if x.notna().any() else "")
    w(t.reindex([o for o in ORDER if o in t.index]).to_markdown())
w("\n## Paired comparison over all scenarios (LODA minus baseline), Wilcoxon signed-rank\n")
for met in ["hidden_auprc", "test_new_auprc", "test_all_auprc"]:
    p = d.pivot_table(index=["mean", "c", "seed"], columns="method", values=met)
    for b in ["naive", "scar", "dfm", "obsclock", "oracle_onset", "oracle_e"]:
        if b in p and "loda" in p:
            diff = (p.loda - p[b]).dropna()
            pv = wilcoxon(diff).pvalue if len(diff) >= 6 and (diff != 0).any() else np.nan
            w(f"- {met}: LODA − {b}: mean {diff.mean():+.4f}, wins {int((diff > 0).sum())}/{len(diff)}, p = {pv:.3g}")
out.close()
