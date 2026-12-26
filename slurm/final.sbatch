#!/bin/bash
# End of project, one CPU job: MOS for every model, then the final reports.
#
#   sbatch slurm/final.sbatch
#
# 1. MOS (calibrate.py) for each forecast model present: fit on 2025 (val),
#    apply to 2026 (test). Writes data/forecasts/<model>_mos.csv.gz.
# 2. Three reports on the 2026 test year:
#      reports/test_hourly  every hourly model (no AIFS), scored at leads 12-36 h
#      reports/test_all     all models incl. AIFS: scored at its 6-hourly leads
#      reports/val          the 2025 year, untuned models (for reference)
# Models not run yet are skipped with a note, so this can run at any stage.
#SBATCH -J final
#SBATCH -p normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x-%j.out

set -uo pipefail
cd ~/norcal-windtune
PY=.venv/bin/python
F=data/forecasts
BASE="$F/climatology.csv.gz $F/climatology_nearest.csv.gz $F/persistence24.csv.gz"

for m in aurora15 aurora15_lora aifs11 hrrr gfs; do
    if compgen -G "$F/$m/*/*.csv.gz" > /dev/null; then
        echo "== MOS $m"
        $PY calibrate.py "$F/$m/*/*.csv.gz" --fit-split val --apply-split test || echo "MOS $m FAILED"
    fi
done

echo "== report: test, hourly models"
$PY report.py "$F/aurora15/*/*.csv.gz" "$F/aurora15_lora/*/*.csv.gz" "$F/hrrr/*/*.csv.gz" "$F/gfs/*/*.csv.gz" \
    "$F/aurora15_mos.csv.gz" "$F/aurora15_lora_mos.csv.gz" "$F/hrrr_mos.csv.gz" "$F/gfs_mos.csv.gz" \
    $BASE --split test --out-dir reports/test_hourly

echo "== report: test, all models (6-hourly leads)"
$PY report.py "$F/aurora15/*/*.csv.gz" "$F/aurora15_lora/*/*.csv.gz" "$F/aifs11/*/*.csv.gz" \
    "$F/hrrr/*/*.csv.gz" "$F/gfs/*/*.csv.gz" "$F/aurora15_mos.csv.gz" "$F/aifs11_mos.csv.gz" \
    $BASE --split test --out-dir reports/test_all

echo "== report: val, untuned"
$PY report.py "$F/aurora15/*/*.csv.gz" "$F/aifs11/*/*.csv.gz" "$F/hrrr/*/*.csv.gz" "$F/gfs/*/*.csv.gz" \
    $BASE --split val --out-dir reports/val
echo "done $(date -u)"
