#!/usr/bin/env bash
# Unrolling at every obs interval: 4 jobs, 2 per GPU.
cd "$(dirname "$0")/.."
PY=${PY:-python}
LOG=experiments/l63_obs_sweep_logs
i=0
for m in unrolling; do for P in L63B L63B20 L63B50 L63B100; do
  j=${P}_$m
  ( [ -f experiments/$j/checkpoints/stage1.pt ] || CUDA_VISIBLE_DEVICES=$((i % 2)) $PY train.py --config-name experiment/$j > $LOG/train_$j.log 2>&1 ) &
  i=$((i+1))
done; done
wait
echo done > $LOG/train3_all.done
