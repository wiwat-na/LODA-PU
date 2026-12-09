#!/bin/bash
# Build the processed data folders from the raw downloads (see data/README.md).
# Usage: bash scripts/prepare_data.sh <raw_dir>   (raw_dir holds HI-Small_Trans.csv, LI-Small_Trans.csv, PaySim csv, Elliptic folder)
set -e
RAW=${1:-data/raw}
cd "$(dirname "$0")/.."
python prepare.py $RAW/HI-Small_Trans.csv data/hi && python features.py data/hi
python prepare.py $RAW/LI-Small_Trans.csv data/li && python features.py data/li
python paysim_prepare.py $RAW/PS_20174392719_1491204439457_log.csv data/paysim
# Rolling temporal windows (revision): origin S hours, train [S, S+248h), test [S+248h, S+496h)
for S in 0 124 248; do mkdir -p data/paysim_f$S; python paysim_prepare.py $RAW/PS_20174392719_1491204439457_log.csv data/paysim_f$S $S; done
