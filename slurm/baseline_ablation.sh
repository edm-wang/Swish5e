#!/bin/bash
# Baseline alone on the half court, adding one difficulty at a time.
set -euo pipefail
OUT=$HOME/swish5e_out/baseline_ablation
mkdir -p "$OUT"
run() {  # <name> <env overrides>
  echo "== $1"
  python scripts/evaluate.py --nworld=2048 --seed=4000 --env_overrides="$2" \
    --output="$OUT/$1.json" --shots_output="$OUT/$1.npz" | grep -E "make rate|miss"
}
run ideal            '{"half_court": true, "gain_randomization": 0.0}'
run gains10          '{"half_court": true, "gain_randomization": 0.1}'
run gains20          '{"half_court": true, "gain_randomization": 0.2}'
run drag             '{"half_court": true, "gain_randomization": 0.0, "air": true}'
run drag_wind        '{"half_court": true, "gain_randomization": 0.0, "air": true, "wind_speed": 3.0}'
run drag_wind_weight '{"half_court": true, "gain_randomization": 0.0, "air": true, "wind_speed": 3.0, "ball_weight_variation": 0.3}'
run everything       '{"half_court": true, "gain_randomization": 0.2, "air": true, "wind_speed": 3.0, "ball_weight_variation": 0.3}'
run wind_only_weight '{"half_court": true, "gain_randomization": 0.0, "air": true, "ball_weight_variation": 0.3}'
