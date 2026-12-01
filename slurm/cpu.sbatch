#!/bin/bash
# Runs one command on a Babel CPU node inside the Swish5e CPU environment,
# building that environment first if it does not exist.
#
#   cd /home/$USER/Swish5e
#   sbatch slurm/cpu.sbatch python scripts/calibrate_baseline.py --shots=64
#   sbatch slurm/cpu.sbatch python -m pytest
#
#SBATCH --job-name=swish5e_cpu
#SBATCH --partition=maxlab-cpu
#SBATCH --qos=maxlab_cpu_qos
#SBATCH --exclude=babel-z9-20
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
umask 002

REPO=${REPO:-$SLURM_SUBMIT_DIR}
# /data is only mounted on compute nodes; keep the venv and caches there.
DATA=${DATA:-/data/user_data/$USER/swish5e}
VENV=${VENV:-$DATA/venv-cpu}
export UV_CACHE_DIR=$DATA/uv-cache
export UV_LINK_MODE=copy
export UV_PYTHON_INSTALL_DIR=$DATA/uv-python
export WARP_CACHE_PATH=$DATA/wp_kernel_cache
# Babel nodes have EGL but not OSMesa.
export MUJOCO_GL=${MUJOCO_GL:-egl}

cd "$REPO"
mkdir -p "$DATA"
if [ ! -x "$VENV/bin/python" ]; then
  make setup VENV="$VENV"
fi
export PATH="$VENV/bin:$PATH"

echo "== $(hostname) $(date) :: $*"
"$@"
