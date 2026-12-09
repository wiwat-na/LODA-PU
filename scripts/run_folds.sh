#!/bin/bash
# Rolling temporal windows on PaySim: for each origin S, train [S, S+248h), test [S+248h, S+496h).
# Run one window at a time (LightGBM uses all cores).  ~6.5 min per scenario on 4 cores, 40 scenarios per window.
set -e; cd "$(dirname "$0")/.."
M=em_const_0,em_const_1,em_haz_1,dfm,oracle_ipw,naive,bagging
for S in 0 124 248; do for c in 0.3 0.1; do for m in iid illicit; do
  TE_LO_MIN=14880 TE_HI_MIN=29760 TEND_MIN=14880 DELAY_MODE=$m MEANS=5,7 CS=$c SEEDS=0,1,2,3,4 METHODS=$M \
    python run_hi_small.py data/paysim_f$S results/raw/fold${S}_${m}_c${c}.csv
done; done; done
