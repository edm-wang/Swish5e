#!/bin/bash
# Evaluates the baseline and one policy trained with `approach_range` at fixed
# shot angles (degrees the hoop is turned from facing the robot), then at
# fixed distances with the angle left random. Run inside the CPU environment:
#
#   sbatch slurm/cpu.sbatch bash slurm/angles.sh <run name> "<trained on>"
#
# Output goes to ~/swish5e_out/<run name>.
set -euo pipefail
NAME=$1
TRAINED_ON=${2:-}
RUN=/data/user_data/$USER/swish5e/runs/$NAME
OUT=$HOME/swish5e_out/$NAME
SHOTS=${SHOTS:-1024}
SEED=${SEED:-2000}
RANDOMIZATION=${RANDOMIZATION:-0.2}
DISTANCE=${DISTANCE:-"[1.5, 3.6]"}
MAX_ANGLE=${MAX_ANGLE:-60}
# More environment arguments for every evaluation, as JSON members ending in
# a comma, for example EXTRA='"air": true, "wind_speed": 3.0,'.
EXTRA=${EXTRA:-}
ANGLES=${ANGLES:-"-60 -45 -30 -15 0 15 30 45 60"}
DISTANCES=${DISTANCES:-"1.5 2.03 2.5 3.0 3.24 3.6"}
mkdir -p "$OUT"

evaluate() {  # <file tag> <env overrides>
  for controller in baseline policy; do
    checkpoint=()
    if [ "$controller" = policy ]; then
      checkpoint=(--checkpoint="$RUN")
    fi
    echo "$1 $controller"
    python scripts/evaluate.py --nworld="$SHOTS" --seed="$SEED" \
      --env_overrides="$2" --output="$OUT/eval_${controller}_$1.json" \
      "${checkpoint[@]}" | grep -E "make rate|miss"
  done
}

for a in $ANGLES; do
  evaluate "a$a" "{$EXTRA \"gain_randomization\": $RANDOMIZATION, \"distance_range\": $DISTANCE, \"approach_range\": [$a, $a]}"
done
for d in $DISTANCES; do
  evaluate "d$d" "{$EXTRA \"gain_randomization\": $RANDOMIZATION, \"distance_range\": [$d, $d], \"approach_range\": [-$MAX_ANGLE, $MAX_ANGLE]}"
done
python scripts/plot_results.py --results="$OUT" --distances_only \
  --train_randomization="$RANDOMIZATION" --trained_on="$TRAINED_ON"
ls -la "$OUT"
