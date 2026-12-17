#!/bin/bash
# Review round 3: R06 (recency-weight controls matched in effective sample size; AFT delay weights fitted with and
# without the truncation term) and R04 (64-iteration traces with checkpoints 1..64 and a training-only stopping rule).
# Outputs results/raw/r3_*.csv. Runtime on 4 CPU cores: about 4 h (Elliptic) + 9 h (PaySim recency) + 8 h (traces).
set -e; cd "$(dirname "$0")/.."

ELL=${1:-data/raw/elliptic_bitcoin_dataset}
S20=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19
DELAY_MODE=degree MEANS=10,17 CS=0.3,0.1 SEEDS=$S20 METHODS=scar,bagging,bag_w_u,bag_w_t,bag_w_x,bag_w_xu,bag_w_lin,bag_w_exp,bag_w_rank,lodax_ipw,lodax_ipw_u \
  python run_elliptic.py $ELL results/raw/r3_ell_degree.csv
for m in iid illicit; do
  TE_LO_MIN=29760 TE_HI_MIN=44580 TEND_MIN=14880 DELAY_MODE=$m MEANS=5,7 CS=0.3 SEEDS=$S20 EXTRA=1 \
    METHODS=bag_w_t,bag_w_lin,bag_w_exp,bag_w_rank,em_const_lin,em_const_exp,em_const_rank \
    python run_hi_small.py data/paysim results/raw/r3_ps_rec_$m.csv
done
for m in iid illicit; do
  TE_LO_MIN=29760 TE_HI_MIN=44580 TEND_MIN=14880 DELAY_MODE=$m MEANS=5,7 CS=0.3 SEEDS=0,1,2,3,4 EXTRA=1 \
    METHODS="em_haz_1@trace=64,em_const_0@trace=64" \
    python run_hi_small.py data/paysim results/raw/r3_ps_iter_$m.csv
done
