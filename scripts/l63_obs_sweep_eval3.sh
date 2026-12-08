#!/usr/bin/env bash
# Evaluate Unrolling per interval as their checkpoints appear.
cd "$(dirname "$0")/.."
PY=${PY:-python}
LOG=experiments/l63_obs_sweep_logs
k=0
for m in unrolling; do
  name=Unrolling
  ( for N in 10 20 50 100; do
      P=L63B$N; [ $N = 10 ] && P=L63B
      while [ ! -f experiments/${P}_$m/checkpoints/stage1.pt ]; do sleep 120; done
      CUDA_VISIBLE_DEVICES=$k $PY eval_l63_obs_sweep.py --part neural --obs-interval $N --methods $name > $LOG/eval_${m}_obs$N.log 2>&1
    done ) &
  k=$((k+1))
done
wait
echo done > $LOG/eval3.done
