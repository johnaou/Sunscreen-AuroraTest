#!/bin/bash
# AIFS Single 1.1 hindcasts for one split, as a job array of 8 shards, at most 4
# running at once (FarmShare's per-user cap is 4 GPUs).
#
#   cd ~/norcal-windtune && mkdir -p logs
#   SPLIT=val sbatch slurm/aifs_hindcast.sbatch   (after bash slurm/aifs_setup.sh)
#   SPLIT=test sbatch slurm/aifs_hindcast.sbatch
#
# Each task stops starting new forecasts 15 minutes before its time limit and
# exits cleanly. Every finished forecast is its own file, so if a task runs out
# of time or the queue kills it, just submit again: done forecasts are skipped.
#SBATCH -J aifs-hindcast
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-7%4
#SBATCH -o logs/%x-%A_%a.out

set -euo pipefail
cd ~/norcal-windtune
source .venv-aifs/bin/activate
export HF_HOME=${HF_HOME:-/scratch/users/$USER/hf}

echo "node $(hostname)   task ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}   split ${SPLIT:-val}   $(date -u)"
python aifs_hindcast.py --split "${SPLIT:-val}" --device cuda \
    --shard "${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}" \
    --time-budget-min 225 "$@"
