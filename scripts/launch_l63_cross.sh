#!/usr/bin/env bash
# Cross-case L63 experiment on 2 machines. Usage:  MACHINE=A scripts/launch_l63_cross.sh   (2x A5000: 3 slots/GPU, DA + evals)
#                                                  MACHINE=B scripts/launch_l63_cross.sh   (2x RTX 2070: 2 slots/GPU, training only)
# Job split: scripts/plan_l63_cross.py (experiments/l63_cross/jobs_<A0|A1|B0|B1>.txt). Resumable (finished runs are skipped).
# Evaluation runs on A once all 13 checkpoints of a train case exist there (copy B's experiments/L63X_* to A, see scripts/sync_l63_cross.sh).
set -u
cd "$(dirname "$0")/.."
MACHINE=${MACHINE:?set MACHINE=A or MACHINE=B}
mkdir -p experiments/l63_cross/logs experiments/l63_cross/eval
python scripts/plan_l63_cross.py > /dev/null
if [ "$MACHINE" = A ]; then SLOTS=${SLOTS:-3}; else SLOTS=${SLOTS:-2}; fi
for g in 0 1; do
  (xargs -P "$SLOTS" -L 1 -a experiments/l63_cross/jobs_${MACHINE}${g}.txt sh -c 'scripts/run_l63_cross_one.sh $0 $1 '"$g") &
done
if [ "$MACHINE" = A ]; then
  CUDA_VISIBLE_DEVICES=0 python eval_cross_l63.py --family da --out experiments/l63_cross/eval > experiments/l63_cross/logs/eval_da.log 2>&1 &
  for c in s0 s1t; do
    (
      until [ "$(ls experiments/L63X_*_${c}_seed42/results.json 2>/dev/null | wc -l)" -ge 13 ]; do sleep 300; done
      g=0; [ "$c" = s1t ] && g=1
      CUDA_VISIBLE_DEVICES=$g python eval_cross_l63.py --family neural --train-cases $c --out experiments/l63_cross/eval_train_$c \
        > experiments/l63_cross/logs/eval_neural_train_$c.log 2>&1
    ) &
  done
fi
wait
