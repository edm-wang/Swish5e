#!/bin/bash
# Evaluates the baseline and one trained policy at fixed shooting distances,
# with the gain randomization the policy trained on. Run it inside the CPU
# environment:
#
#   sbatch slurm/cpu.sbatch bash slurm/distances.sh <run name> "<train range>"
#
# <train range> is text for the figure, for example "1.5-3.6 m". At the scale
# of the mini hoop the free-throw line is 2.03 m from the rim and the
# three-point line 3.24 m. Output goes to ~/swish5e_out/<run name>.
set -euo pipefail
NAME=$1
TRAINED_ON=${2:-}
RUN=/data/user_data/$USER/swish5e/runs/$NAME
OUT=$HOME/swish5e_out/$NAME
SHOTS=${SHOTS:-1024}
SEED=${SEED:-2000}
RANDOMIZATION=${RANDOMIZATION:-0.2}
DISTANCES=${DISTANCES:-"1.5 1.75 2.03 2.25 2.5 2.75 3.0 3.24 3.6"}
mkdir -p "$OUT"

for d in $DISTANCES; do
  overrides="{\"gain_randomization\": $RANDOMIZATION, \"distance_range\": [$d, $d]}"
  for controller in baseline policy; do
    checkpoint=()
    if [ "$controller" = policy ]; then
      checkpoint=(--checkpoint="$RUN")
    fi
    echo "distance $d $controller"
    python scripts/evaluate.py --nworld="$SHOTS" --seed="$SEED" \
      --env_overrides="$overrides" --output="$OUT/eval_${controller}_d$d.json" \
      "${checkpoint[@]}" | grep -E "make rate|miss"
  done
done
python scripts/plot_results.py --results="$OUT" --distances_only \
  --train_randomization="$RANDOMIZATION" --trained_on="$TRAINED_ON"
ls -la "$OUT"
