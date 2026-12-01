#!/bin/bash
# Produces the result files for one training run: baseline and policy at four
# gain-randomization levels, the uncalibrated baseline, figures and a clip.
# Run it inside the CPU environment:
#
#   sbatch slurm/cpu.sbatch bash slurm/results.sh <run name>
#
# Output goes to ~/swish5e_out/<run name>, which is readable from the login node.
set -euo pipefail
NAME=$1
RUN=/data/user_data/$USER/swish5e/runs/$NAME
OUT=$HOME/swish5e_out/$NAME
SHOTS=${SHOTS:-1024}
SEED=${SEED:-2000}
mkdir -p "$OUT"
cp "$RUN"/events.out.tfevents.* "$RUN"/eval_*.json "$OUT"/ 2>/dev/null || true

evaluate() {  # evaluate <output name> <env overrides> [extra flags]
  python scripts/evaluate.py --nworld="$SHOTS" --seed="$SEED" \
    --env_overrides="$2" --output="$OUT/$1.json" "${@:3}" |
    grep -E "controller|make rate|miss"
}
for r in 0.0 0.1 0.2 0.3; do
  evaluate "eval_baseline_r$r" "{\"gain_randomization\": $r}"
  evaluate "eval_policy_r$r" "{\"gain_randomization\": $r}" --checkpoint="$RUN"
done
evaluate eval_uncalibrated_r0.0 '{"gain_randomization": 0.0, "speed_scale": 1.0}'

python scripts/plot_results.py --results="$OUT"
python scripts/render_shot.py --checkpoint="$RUN" --shots=6 --seed=7 \
  --output="$OUT/compare.mp4"
ls -la "$OUT"
