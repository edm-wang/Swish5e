#!/bin/bash
# Records every shot of the baseline and one policy on the half court, for
# the map of make rate by where the robot stands. Run inside the CPU
# environment:
#
#   sbatch slurm/cpu.sbatch bash slurm/court_map.sh <run name> '<env overrides>'
#
# Output goes to ~/swish5e_out/<run name>/shots_<controller>_<seed>.npz.
set -euo pipefail
NAME=$1
OVERRIDES=$2
RUN=/data/user_data/$USER/swish5e/runs/$NAME
OUT=$HOME/swish5e_out/$NAME
SHOTS=${SHOTS:-4096}
mkdir -p "$OUT"
for seed in 3000 3001; do
  for controller in baseline policy; do
    checkpoint=()
    if [ "$controller" = policy ]; then
      checkpoint=(--checkpoint="$RUN")
    fi
    python scripts/evaluate.py --nworld="$SHOTS" --seed="$seed" \
      --env_overrides="$OVERRIDES" \
      --shots_output="$OUT/shots_${controller}_$seed.npz" \
      "${checkpoint[@]}" | grep -E "make rate|miss"
  done
done
# The training log, for the learning curve.
cp "$RUN"/events.out.tfevents.* "$OUT"/ 2>/dev/null || true
ls -la "$OUT" | tail -8
