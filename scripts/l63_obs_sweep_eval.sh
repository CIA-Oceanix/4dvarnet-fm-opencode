#!/usr/bin/env bash
# Evaluate all L63 methods per obs interval. DA chain on GPU0, neural chain on GPU1 (waits for checkpoints).
cd "$(dirname "$0")/.."
PY=${PY:-python}
LOG=experiments/l63_obs_sweep_logs
INTERVALS="10 20 50 100"
( for N in $INTERVALS; do
    CUDA_VISIBLE_DEVICES=0 $PY eval_l63_obs_sweep.py --part da --obs-interval $N > $LOG/eval_da_obs$N.log 2>&1
  done; echo done > $LOG/eval_da.done ) &
( for N in $INTERVALS; do
    P=L63B$N; [ $N = 10 ] && P=L63B
    for m in directunet_monaiM vanillacfm_monaiM sda2_monaiM; do
      while [ ! -f experiments/${P}_$m/checkpoints/stage1.pt ]; do sleep 120; done
    done
    while [ ! -f experiments/${P}_mmnet/checkpoints/stage1.pt ]; do sleep 120; done
    CUDA_VISIBLE_DEVICES=1 $PY eval_l63_obs_sweep.py --part neural --obs-interval $N > $LOG/eval_neural_obs$N.log 2>&1
  done; echo done > $LOG/eval_neural.done ) &
wait
