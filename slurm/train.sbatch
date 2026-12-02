#!/bin/bash
# Trains the UR5e shot policy on one Babel GPU, then evaluates the baseline and
# the trained policy on the same unseen hoops.
#
#   cd /home/$USER/Swish5e
#   RUN_NAME=first sbatch slurm/train.sbatch [extra train.py flags]
#
# Uses the preemptible pool, so the job requeues itself and resumes from the
# newest checkpoint in the run directory. Never point this at the lab's own
# GPUs (the `maxlab` partition).
#SBATCH --job-name=sw5e_train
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
# /data is only mounted on compute nodes; keep the venv, caches and runs there.
DATA=${DATA:-/data/user_data/$USER/swish5e}
VENV=${VENV:-$DATA/venv-cu12}
RUN=${RUN:-$DATA/runs/${RUN_NAME:-ur5e_shot}}
EVAL_SHOTS=${EVAL_SHOTS:-2048}
EVAL_SEED=${EVAL_SEED:-1000}
# JSON environment arguments for the final evaluation; set it to match
# --env_overrides when those change the policy's observation.
EVAL_ENV_OVERRIDES=${EVAL_ENV_OVERRIDES:-}
export UV_CACHE_DIR=$DATA/uv-cache
export UV_LINK_MODE=copy
export UV_PYTHON_INSTALL_DIR=$DATA/uv-python
# Babel nodes have EGL but not OSMesa.
export MUJOCO_GL=${MUJOCO_GL:-egl}

cd "$REPO"
mkdir -p "$DATA" "$RUN"
if [ ! -x "$VENV/bin/python" ]; then
  make setup-cu12 VENV="$VENV"
fi
export PATH="$VENV/bin:$PATH"
echo "== $(hostname) $(date) run=$RUN commit=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

resume=()
latest=$(ls -t "$RUN"/model_*.pt 2>/dev/null | head -n 1 || true)
if [ -n "$latest" ]; then
  resume=(--resume_path="$latest")
fi

python scripts/train.py \
  --logdir="$RUN" \
  --wp_kernel_cache_dir="$DATA/wp_kernel_cache" \
  "${resume[@]}" "$@"

for controller in baseline policy; do
  checkpoint=()
  if [ "$controller" = policy ]; then
    checkpoint=(--checkpoint="$RUN")
  fi
  python scripts/evaluate.py --device=cuda:0 --nworld="$EVAL_SHOTS" \
    --seed="$EVAL_SEED" --output="$RUN/eval_$controller.json" \
    ${EVAL_ENV_OVERRIDES:+--env_overrides="$EVAL_ENV_OVERRIDES"} \
    "${checkpoint[@]}"
done
