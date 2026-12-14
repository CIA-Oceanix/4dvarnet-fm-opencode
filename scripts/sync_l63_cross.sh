#!/usr/bin/env bash
# usage: scripts/sync_l63_cross.sh push <user@hostB:/path/to/repo>   (A -> B: code, data caches, norm stats; run before launching on B)
#        scripts/sync_l63_cross.sh pull <user@hostB:/path/to/repo>   (B -> A: finished checkpoints; run when B is done)
set -eu
cd "$(dirname "$0")/.."
mode=$1; remote=$2
case $mode in
  push)
    rsync -avz --exclude experiments/ --exclude outputs/ --exclude '__pycache__' --exclude '.git' --exclude 'reports/' ./ "$remote"/
    rsync -avz experiments/l63_norm_stats.pt "$remote"/experiments/
    ;;
  pull)
    rsync -avz --include 'L63X_*_seed42/' --include 'L63X_*_seed42/**' --exclude '*' "$remote"/experiments/ experiments/
    ;;
esac
