#!/bin/bash
# Trains the UR5e shot policy on one Babel GPU. NOT YET RUN: check it against
# the lab's Babel notes before the first submission.
#
#   cd /home/$USER/Swish5e && sbatch slurm/train.sbatch [extra train.py flags]
#
# Uses the preemptible pool, so the job requeues itself and resumes from the
# newest checkpoint in the run directory. Never point this at the lab's own
# GPUs (the `maxlab` partition).
#SBATCH --job-name=swish5e_train
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
umask 002

REPO=${REPO:-$SLURM_SUBMIT_DIR}
# /data is only mounted on compute nodes; keep the venv and runs there.
DATA=${DATA:-/data/user_data/$USER/swish5e}
VENV=${VENV:-$DATA/venv}
RUN=${RUN:-$DATA/runs/ur5e_shot}

cd "$REPO"
if [ ! -x "$VENV/bin/python" ]; then
  mkdir -p "$DATA"
  make setup-cu12 VENV="$VENV"
fi
mkdir -p "$RUN"

resume=()
latest=$(ls -t "$RUN"/model_*.pt 2>/dev/null | head -n 1 || true)
if [ -n "$latest" ]; then
  resume=(--resume_path="$latest")
fi

"$VENV/bin/python" scripts/train.py \
  --logdir="$RUN" \
  --wp_kernel_cache_dir="$DATA/wp_kernel_cache" \
  "${resume[@]}" "$@"
