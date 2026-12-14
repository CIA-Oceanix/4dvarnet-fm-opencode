#!/usr/bin/env bash
# usage: run_l63_cross_one.sh <model-key> <train-case> <gpu>
set -u
cd "$(dirname "$0")/.."
k=$1; c=$2; g=$3
d=experiments/L63X_${k}_${c}_seed42
mkdir -p experiments/l63_cross/logs
if [ -f "$d/results.json" ]; then echo "skip $k $c (done)"; exit 0; fi
CUDA_VISIBLE_DEVICES=$g python train.py --config-name experiment/L63X_${k}_${c} > experiments/l63_cross/logs/train_${k}_${c}.log 2>&1
