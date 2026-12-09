#!/bin/bash
# All Elliptic runs (delay 10/17 steps, c 0.3/0.1, 5 seeds; mechanisms iid and degree).
# Usage: bash scripts/run_elliptic.sh <elliptic_bitcoin_dataset dir>
set -e; cd "$(dirname "$0")/.."
ELL=${1:-data/raw/elliptic_bitcoin_dataset}
for m in degree iid; do
  DELAY_MODE=$m MEANS=10,17 SEEDS=0,1,2,3,4 METHODS=naive,bagging,nnpu,sign_nnpu,scar,sar_em_bd,dfm,dladf,loda,loda_ipw,lodax_ipw,oracle_ipw,bag_ipw,bag_ipw_neg,bag_oracle python run_elliptic.py $ELL results/raw/ell_$m.csv
  PUGNN_LOSS=sigmoid DELAY_MODE=$m MEANS=10,17 SEEDS=0,1,2,3,4 METHODS=pugnn python run_elliptic.py $ELL results/raw/ell_$m.csv
  DELAY_MODE=$m MEANS=10,17 SEEDS=0,1,2,3,4 METHODS=aiconly python run_elliptic.py $ELL results/raw/aic_ell_$m.csv
done
