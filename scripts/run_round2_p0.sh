#!/bin/bash
# Review round 2, Phase B (P0-04/P0-05): all main results re-run under the new random-stream protocol
# (common random numbers per method, deterministic LightGBM), with untruncated / truncated / oracle weights on the
# same backbones. Elliptic first (fast), then PaySim (5 seeds). Outputs results/raw/p0_*.csv (+ .manifest.json).
set -e; cd "$(dirname "$0")/.."
ELL=${1:-data/raw/elliptic_bitcoin_dataset}
for m in degree iid; do
  DELAY_MODE=$m MEANS=10,17 CS=0.3,0.1 SEEDS=0,1,2,3,4 METHODS=naive,bagging,bag_w_u,bag_w_t,bag_w_o,bag_w_x,bag_ipw,bag_ipw_neg,bag_oracle,nnpu,sign_nnpu,scar,sar_em_bd,dfm,dladf,loda,ipw_u,loda_ipw,ipw_o,lodax_ipw,oracle_ipw \
    python run_elliptic.py $ELL results/raw/p0_ell_$m.csv 
done
M=naive,bagging,bag_w_u,bag_w_t,bag_w_o,bag_ipw,bag_ipw_neg,em_const_0,em_const_u,em_const_1,em_const_o,em_obs_0,em_obs_1,em_unif_0,em_unif_1,em_haz_0,em_haz_u,em_haz_1,em_haz_o,em_orc_0,em_orc_1,lodax_ipw,oracle_ipw,cfix_1,cfix_05,cfix_2,naive_ipw,dfm,sar_em_bd,dladf,nnpu,sign_nnpu
for c in 0.3 0.1; do for m in iid illicit; do
  TE_LO_MIN=29760 TE_HI_MIN=44580 TEND_MIN=14880 DELAY_MODE=$m MEANS=5,7 CS=$c SEEDS=0,1,2,3,4 EXTRA=1 METHODS=$M \
    python run_hi_small.py data/paysim results/raw/p0_ps_${m}_c${c}.csv 
done; done
echo DONE > results/raw/p0.done
