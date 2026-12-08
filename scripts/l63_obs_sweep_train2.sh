#!/usr/bin/env bash
# UNet-curvature MM-Net at every obs interval; 2 slots per GPU.
cd "$(dirname "$0")/.."
PY=${PY:-python}
LOG=experiments/l63_obs_sweep_logs
JOBS=(L63B_mmnet_unet L63B20_mmnet_unet L63B50_mmnet_unet L63B100_mmnet_unet)
for i in 0 1 2 3; do
  ( j=${JOBS[$i]}; [ -f experiments/$j/checkpoints/stage1.pt ] || CUDA_VISIBLE_DEVICES=$((i % 2)) $PY train.py --config-name experiment/$j > $LOG/train_$j.log 2>&1 ) &
done
wait
echo done > $LOG/train2_all.done
