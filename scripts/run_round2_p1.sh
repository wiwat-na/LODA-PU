#!/bin/bash
# Review round 2, Phase C (P1 core). Run after run_round2_p0.sh (the 20-seed contrasts reuse its seeds 0-4). Outputs results/raw/p1_*.csv (+ manifests).
set -e; cd "$(dirname "$0")/.."

ELL=${1:-data/raw/elliptic_bitcoin_dataset}
# P1-02: Elliptic, seeds 5-19 (with seeds 0-4 from p0: 20 seeds), primary methods only
for m in degree iid; do
  DELAY_MODE=$m MEANS=10,17 CS=0.3,0.1 SEEDS=5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 METHODS=scar,loda,ipw_u,loda_ipw,lodax_ipw,oracle_ipw,dfm,bagging,bag_w_u,bag_w_t,bag_w_x,bag_ipw,bag_ipw_neg \
    python run_elliptic.py $ELL results/raw/p1_ell20_$m.csv 
done
# P1-01 + P1-06: AMLworld core grid, delay/window ratio 0.2 / 0.6 / 1.0 (window 5 days), c 0.1 / 0.3, iid and activity-dependent delay
for d in hi li; do for m in iid activity; do
  DELAY_MODE=$m MEANS=1,3,5 CS=0.3,0.1 SEEDS=0,1,2,3,4 EXTRA=1 METHODS=em_const_0,em_const_u,em_const_1,em_haz_1,lodax_ipw,oracle_ipw,dfm,bagging,bag_w_t,bag_ipw \
    python run_hi_small.py data/$d results/raw/p1_aml_${d}_$m.csv 
done; done
# P1-04 / P1-05: weight floor and iteration sensitivity, PaySim c = 0.3 (largest weights), seeds 0-4
F="em_haz_1@floor=0.000001,em_haz_1@floor=0.01,em_haz_1@floor=0.02,em_haz_1@floor=0.1,bag_w_t@floor=0.000001,bag_w_t@floor=0.01,bag_w_t@floor=0.1"
I="em_haz_1@it=1,em_haz_1@it=2,em_haz_1@it=8,em_haz_1@it=16,em_const_0@it=1,em_const_0@it=8,em_const_0@it=16"
for m in iid illicit; do
  TE_LO_MIN=29760 TE_HI_MIN=44580 TEND_MIN=14880 DELAY_MODE=$m MEANS=5,7 CS=0.3 SEEDS=0,1,2,3,4 METHODS=$F,$I \
    python run_hi_small.py data/paysim results/raw/p1_stab_$m.csv 
done
# P1-02: PaySim seeds 5-19, primary methods
for c in 0.3 0.1; do for m in iid illicit; do
  TE_LO_MIN=29760 TE_HI_MIN=44580 TEND_MIN=14880 DELAY_MODE=$m MEANS=5,7 CS=$c SEEDS=5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 EXTRA=1 \
    METHODS=em_const_0,em_const_u,em_const_1,em_haz_1,lodax_ipw,oracle_ipw,dfm,bagging,bag_w_u,bag_w_t,bag_ipw \
    python run_hi_small.py data/paysim results/raw/p1_ps20_${m}_c${c}.csv 
done; done
echo DONE > results/raw/p1.done
