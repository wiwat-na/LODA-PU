#!/bin/bash
# Revision runs on PaySim (delay 5/7 days, c 0.3/0.1, 5 seeds, both mechanisms):
# factorial ablation onset model x IPW (em_{const,obs,unif,haz,orc}_{0,1}), reporting-rate sensitivity (cfix_*),
# IPW-only LightGBM (naive_ipw), weight diagnostics and practical metrics (EXTRA=1).  ~12 min per scenario on 4 cores.
set -e; cd "$(dirname "$0")/.."
M=em_const_0,em_const_1,em_obs_0,em_obs_1,em_unif_0,em_unif_1,em_haz_0,em_haz_1,em_orc_0,em_orc_1,oracle_ipw,cfix_1,cfix_05,cfix_2,naive_ipw,naive,dfm,bagging
for c in 0.3 0.1; do for m in iid illicit; do
  TE_LO_MIN=29760 TE_HI_MIN=44580 TEND_MIN=14880 DELAY_MODE=$m MEANS=5,7 CS=$c SEEDS=0,1,2,3,4 EXTRA=1 METHODS=$M \
    python run_hi_small.py data/paysim results/raw/rev_${m}_c${c}.csv
done; done
