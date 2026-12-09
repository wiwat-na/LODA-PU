#!/bin/bash
# All PaySim runs behind the PaySim tables (delay 5/7 days, c 0.3/0.1, 5 seeds; mechanisms iid and illicit-count).
# Runs are resumable: a finished (mean, c, seed, method) is skipped. Output goes to results/raw/.
set -e; cd "$(dirname "$0")/.."
export TE_LO_MIN=29760 TE_HI_MIN=44580 TEND_MIN=14880
D=data/paysim; O=results/raw
run() { DELAY_MODE=$1 MEANS=$2 CS=$3 SEEDS=$4 METHODS=$5 python run_hi_small.py $D $O/$6; }
run iid     1,3,5,7 0.3,0.1 0,1,2,3,4 naive,scar,loda,oracle_e paysim1.csv
run illicit 1,3,5,7 0.3,0.1 0,1,2,3,4 naive,scar,loda,oracle_e paysim2_illicit.csv
for m in iid illicit; do
  run $m 5,7 0.3,0.1 0,1,2,3,4 loda_ipw,oracle_ipw ipw_$m.csv
  run $m 5,7 0.3,0.1 0,1,2,3,4 bagging,nnpu,sar_em_bd,dfm,obsclock bl_$m.csv
  run $m 5,7 0.3,0.1 0,1,2,3,4 lodax_ipw,dladf,sign_nnpu r3_$m.csv
  run $m 5,7 0.3,0.1 0,1,2,3,4 bag_ipw,bag_ipw_neg,bag_oracle r4_$m.csv
  run $m 5,7 0.1 0,1,2,3,4 loda_cknown,oracle_onset diag_c01_$m.csv
  run $m 5,7 0.3,0.1 0,1,2,3,4 aiconly aic_ps_$m.csv
  FIT_FAMILY=expon run $m 5,7 0.3 0,1,2,3,4 loda_ipw misspec_expon_$m.csv
  # PU-GNN: logistic nnPU loss (the sigmoid loss collapses at prior ~1%), 3 seeds (~22 min per run on 4 CPU cores)
  PUGNN_LOSS=logistic GNN_EPOCHS=60 GNN_EVAL=5 GNN_LR=0.01 GNN_H=32 run $m 5,7 0.3,0.1 0,1,2 pugnn r5_$m.csv
done
PUGNN_LOSS=sigmoid GNN_EPOCHS=60 GNN_EVAL=5 GNN_LR=0.01 GNN_H=32 run iid 5 0.3 0 pugnn r5_sigmoid_probe.csv
