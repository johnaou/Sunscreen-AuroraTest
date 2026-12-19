#!/bin/bash
# LoRA fine-tune of Aurora 1.5 on NorCal station winds, one L40S.
#
#   cd ~/norcal-windtune && mkdir -p logs && sbatch slurm/finetune.sbatch
#
# Checkpoints to scratch every 25 steps and stops 15 minutes before the time
# limit. To continue training, submit the same script again: it resumes from
# $SCRATCH/aurora_lora/last.pt. The best adapter so far (lowest val-year loss)
# is always at $SCRATCH/aurora_lora/best.pt -- copy it to home when done,
# because scratch is purged after 90 days.
#
# First run after the smoke test: try --steps 50 --val-every 25 to measure
# seconds per step and peak memory before committing to the full run.
#SBATCH -J aurora-lora
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd ~/norcal-windtune
source .venv/bin/activate
export HF_HOME=${HF_HOME:-/scratch/users/$USER/hf}
SCRATCH=${SCRATCH:-/scratch/users/$USER}

echo "node $(hostname)   job $SLURM_JOB_ID   $(date -u)"
python finetune_aurora.py --device cuda --ckpt-dir "$SCRATCH/aurora_lora" \
    --steps "${STEPS:-2000}" --time-budget-min 225 "$@"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
