#!/bin/bash
# SFNO / Pangu6 / FuXi hindcasts (Earth2Studio) for one split, as a job array of
# 8 shards, at most 4 running at once (FarmShare's per-user GPU cap).
#
#   cd ~/norcal-windtune && mkdir -p logs        (after bash slurm/e2s_setup.sh)
#   MODEL=sfno SPLIT=val  sbatch --exclude=oat-01 slurm/e2s_hindcast.sbatch
#   MODEL=sfno SPLIT=test sbatch --exclude=oat-01 slurm/e2s_hindcast.sbatch
#
# Each task stops starting new forecasts 15 minutes before its time limit.
# Every finished forecast is its own file: submit again to continue.
#SBATCH -J e2s-hindcast
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-7%4
#SBATCH -o logs/%x-%A_%a.out

set -euo pipefail
cd ~/norcal-windtune
source slurm/e2s_env.sh
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
.venv-e2s/bin/python -c "import torch; print('torch', torch.__version__, 'CUDA available:', torch.cuda.is_available())"
: "${MODEL:?set MODEL=sfno, pangu6 or fuxi}"

echo "node $(hostname)   task ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}   model $MODEL   split ${SPLIT:-val}   $(date -u)"
.venv-e2s/bin/python e2s_hindcast.py --model "$MODEL" --split "${SPLIT:-val}" --device cuda \
    --shard "${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}" \
    --time-budget-min 225 "$@"
