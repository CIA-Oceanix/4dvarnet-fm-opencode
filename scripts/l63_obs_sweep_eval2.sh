#!/usr/bin/env bash
# Neural eval: models trained for 50/100 now; MM-Net-UNet per interval once its checkpoint exists.
cd "$(dirname "$0")/.."
PY=${PY:-python}
LOG=experiments/l63_obs_sweep_logs
( for N in 50 100; do
    CUDA_VISIBLE_DEVICES=1 $PY eval_l63_obs_sweep.py --part neural --obs-interval $N --methods D-Unet CFM SDA2 D-Unet+SDA2 > $LOG/eval_neural_obs${N}.log 2>&1
  done; echo done > $LOG/eval2a.done ) &
( for N in 10 20 50 100; do
    P=L63B$N; [ $N = 10 ] && P=L63B
    while [ ! -f experiments/${P}_mmnet_unet/checkpoints/stage1.pt ]; do sleep 120; done
    CUDA_VISIBLE_DEVICES=$((N % 3 == 1 ? 0 : 1)) $PY eval_l63_obs_sweep.py --part neural --obs-interval $N --methods MM-Net-UNet > $LOG/eval_mmnetunet_obs$N.log 2>&1
  done; echo done > $LOG/eval2b.done ) &
wait
