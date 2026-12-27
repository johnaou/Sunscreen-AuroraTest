#!/bin/bash
# End of project, one CPU job: MOS for every model, then the final reports.
#
#   sbatch slurm/final.sbatch
#
# 1. MOS (calibrate.py) for each forecast model present: fit on 2025 (val),
#    apply to 2026 (test). Writes data/forecasts/<model>_mos.csv.gz.
# 2. Three reports on the 2026 test year:
#      reports/test_hourly  every hourly model (Aurora, HRRR, GFS), every lead 12-36 h
#      reports/test_all     all models incl. the 6-hourly ones (AIFS, SFNO, Pangu,
#                           FuXi): every model scored at leads 12, 18, 24, 30, 36 h
#      reports/val          the 2025 year, untuned models (for reference)
#    Both test reports also get conformal 90 % wind-speed intervals (conformal.py):
#    calibrated on 2025, coverage checked on 2026 -> conformal.md, linked from README.md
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

for m in aurora15 aurora15_lora aifs11 sfno pangu6 fuxi hrrr gfs; do
    if compgen -G "$F/$m/*/*.csv.gz" > /dev/null; then
        echo "== MOS $m"
        $PY calibrate.py "$F/$m/*/*.csv.gz" --fit-split val --apply-split test || echo "MOS $m FAILED"
    fi
done

echo "== report: test, hourly models"
$PY report.py "$F/aurora15/*/*.csv.gz" "$F/aurora15_lora/*/*.csv.gz" "$F/hrrr/*/*.csv.gz" "$F/gfs/*/*.csv.gz" \
    "$F/aurora15_mos.csv.gz" "$F/aurora15_lora_mos.csv.gz" "$F/hrrr_mos.csv.gz" "$F/gfs_mos.csv.gz" \
    $BASE --split test --out-dir reports/test_hourly
$PY conformal.py "$F/aurora15/*/*.csv.gz" "$F/aurora15_lora/*/*.csv.gz" "$F/hrrr/*/*.csv.gz" "$F/gfs/*/*.csv.gz" \
    $BASE --cal-split val --split test --out-dir reports/test_hourly || echo "conformal test_hourly FAILED"

set -f  # pass the patterns below to report.py unexpanded
echo "== report: test, all models (6-hourly leads)"
M6="aifs11 sfno pangu6 fuxi"
ALL=""; for m in aurora15 aurora15_lora $M6 hrrr gfs; do ALL="$ALL $F/$m/*/*.csv.gz $F/${m}_mos.csv.gz"; done
$PY report.py $ALL $BASE --split test --out-dir reports/test_all
$PY conformal.py $ALL $BASE --cal-split val --split test --out-dir reports/test_all || echo "conformal test_all FAILED"

echo "== report: val, untuned"
VAL=""; for m in aurora15 $M6 hrrr gfs; do VAL="$VAL $F/$m/*/*.csv.gz"; done
$PY report.py $VAL $BASE --split val --out-dir reports/val
echo "done $(date -u)"
