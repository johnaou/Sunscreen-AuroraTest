#!/bin/bash
# Smoke test: two Aurora 1.5 forecasts on one L40S, timed.
# Answers: does the pipeline run end to end on FarmShare, can a compute node
# read ARCO-ERA5, and how many seconds does one forecast cost?
#
#   cd ~/norcal-windtune && mkdir -p logs && sbatch slurm/smoke.sbatch
#
# Short and 1 GPU on purpose: that is what the scheduler can backfill.
#SBATCH -J aurora-smoke
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd ~/norcal-windtune
source .venv/bin/activate
export HF_HOME=${HF_HOME:-/scratch/users/$USER/hf}

echo "node $(hostname)   job $SLURM_JOB_ID   $(date -u)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python hindcast.py --split val --limit 2 --device cuda
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo "done $(date -u)"
