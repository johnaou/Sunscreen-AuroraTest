#!/bin/bash
# HRRR + GFS operational baselines for one split. CPU only: no GPU queue.
# Downloads ~30 MB (HRRR) + ~10 MB (GFS) per init, ~30 GB per split for both.
#
#   SPLIT=val sbatch slurm/nwp.sbatch      (then SPLIT=test)
#
# Resumable: re-submit to fill in anything missing or failed.
#SBATCH -J nwp-baselines
#SBATCH -p normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH -o logs/%x-%j.out

set -uo pipefail
cd ~/norcal-windtune
source .venv/bin/activate
echo "node $(hostname)   split ${SPLIT:-val}   $(date -u)"
python nwp_baseline.py --model gfs  --split "${SPLIT:-val}" --workers 8
python nwp_baseline.py --model hrrr --split "${SPLIT:-val}" --workers 8
