#!/usr/bin/env bash
# Train all L63 models for the obs-interval sweep; 2 slots per GPU, jobs pulled from a shared queue.
cd "$(dirname "$0")/.."
PY=${PY:-python}
LOG=experiments/l63_obs_sweep_logs
JOBS=()
for N in 20 50 100; do
  for m in vanillacfm_monaiM directunet_monaiM sda2_monaiM mmnet; do JOBS+=("L63B${N}_$m"); done
done
worker() {
  local gpu=$1 slot=$2
  for ((i=slot; i<${#JOBS[@]}; i+=4)); do
    j=${JOBS[$i]}
    [ -f experiments/$j/checkpoints/stage1.pt ] && continue
    CUDA_VISIBLE_DEVICES=$gpu $PY train.py --config-name experiment/$j > $LOG/train_$j.log 2>&1
  done
}
worker 0 0 & worker 1 1 & worker 0 2 & worker 1 3 &
wait
echo done > $LOG/train_all.done
