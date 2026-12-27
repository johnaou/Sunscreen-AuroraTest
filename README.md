# norcal-windtune

Fine-tuning open AI weather models for **day-ahead 10 m wind speed and direction**
in Northern California, scored against ASOS stations on one shared benchmark.

- **Part A (current):** fine-tune Aurora 1.5, AIFS, WeatherNext 2-mini, StormCast
  and Prithvi WxC, and compare them.
- **Part B (next):** feed Aurora into Ai2's Vernier 100 m terrain downscaler in
  place of HRRR.

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full plan and the v1 findings.

## Layout

| File | What it does |
|---|---|
| `norcal.py` | The benchmark: domain, time splits, station roles. The single source of truth |
| `build_obs.py` | Downloads every station-year of ASOS obs into `data/obs/` |
| `obs.py` | Fetches, cleans and writes ASOS wind for one station and window |
| `wind.py` | u/v ↔ speed/direction (meteorological convention) |
| `score.py` | Healdsburg metrics: circular direction MAE/bias, speed MAE/bias, vector RMSE |
| `bench.py` | Scores any model's point forecasts on the benchmark (by station group × season, with CIs) |
| `baselines.py` | Climatology and 24 h persistence: the floor every model must beat |
| `era5.py` | ERA5 download from the Copernicus CDS (v1 Aurora 0.25° batch builder) |
| `forecast.py` | v1 single-site Aurora rollout → forecast CSV |
| `era5_v1p5.py` | ERA5 → Aurora 1.5 input batch, from ARCO-ERA5 (Google Cloud) or the CDS |
| `points.py` | Bilinear interpolation of any lat/lon grid to the stations |
| `hindcast.py` | Aurora 1.5 hindcasts at every station → benchmark point forecasts (resumable, shardable) |
| `calibrate.py` | The calibration floor: per-station ridge MOS on any model's forecasts (pooled at held-out stations) |
| `aifs_hindcast.py` | ECMWF AIFS Single 1.1 hindcasts (ERA5 → N320, 6-hourly leads); own env `.venv-aifs` (`slurm/aifs_setup.sh`) |
| `conformal.py` | Conformal 90 % wind-speed intervals per model: calibrated on 2025, coverage and width checked on 2026 by station group and season; standard split rule and the DKW (PAC) rule of Liu-Schiaffini et al., PNAS 2026 |
| `e2s_hindcast.py` | Models 3–5 through NVIDIA Earth2Studio: FourCastNet SFNO, Pangu-Weather 6 h, FuXi (ERA5 0.25°, 6-hourly leads; FuXi's relative humidity and 6 h precipitation derived from ERA5); own env `.venv-e2s` (`slurm/e2s_setup.sh`) |
| `nwp_baseline.py` | Operational baselines: NOAA HRRR (3 km) and GFS (0.25°) from dynamical.org Zarr, HRRR winds rotated to earth-relative |
| `status.py` | One-command project state: forecasts done per model/split, sanity check (NaN, speed, direction error), obs coverage, fine-tune progress |
| `report.py` | Leaderboard + figures (`reports/<split>/`): skill vs climatology, paired-bootstrap significance, season / lead / station-map figures |
| `finetune_aurora.py` | LoRA fine-tune of Aurora 1.5 on training-station winds (push-forward, val early-stop, resumable) |
| `slurm/` | FarmShare job scripts: `smoke.sbatch` (2 forecasts, timed), `hindcast.sbatch` (job array), `finetune.sbatch`, `nwp.sbatch` (CPU), `aifs_setup.sh` + `aifs_hindcast.sbatch`, `e2s_setup.sh` + `e2s_hindcast.sbatch` (`MODEL=sfno|pangu6|fuxi`), `final.sbatch` (MOS for all + final reports) |
| `docs/NorCal_Wind_Primer.pdf` | Background primer on every concept in the project (sources in `docs/primer_src/`) |
| `checks/` | Tests for each module |
| `.reference/` | The original v1 Test 1–3 scripts, kept for reference |

## On FarmShare

```bash
python hindcast.py --prefetch          # login node: cache checkpoint + static, test ERA5 access
mkdir -p logs && sbatch slurm/smoke.sbatch           # 2 forecasts on one L40S, timed
SPLIT=val sbatch slurm/nwp.sbatch                    # HRRR + GFS baselines (CPU partition)
SPLIT=val sbatch slurm/hindcast.sbatch               # then the full 2025 year (re-submit to resume)
python bench.py data/forecasts/{aurora15,hrrr,gfs}/*/*.csv.gz data/forecasts/*.csv.gz --split val
python calibrate.py 'data/forecasts/aurora15/*/*.csv.gz' --fit-split val --apply-split test   # MOS floor
python report.py 'data/forecasts/*/*/*.csv.gz' 'data/forecasts/*.csv.gz' --split val   # -> reports/val/README.md
sbatch slurm/finetune.sbatch                         # LoRA fine-tune (re-submit to resume)
SPLIT=test sbatch slurm/hindcast.sbatch --lora $SCRATCH/aurora_lora/best.pt --label aurora15_lora
```

## Setup

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
```

ERA5 needs a Copernicus CDS key in `~/.cdsapirc`. Aurora can't run on Apple MPS,
so use `--device cpu` locally or a CUDA GPU.

## Quick start

```bash
python norcal.py                  # station list -> norcal_stations.csv
python build_obs.py               # obs archive  -> data/obs/  (re-runnable)
python baselines.py               # -> data/forecasts/*.csv.gz
python bench.py data/forecasts/*.csv.gz --split val
python obs.py --station STS --start 2025-07-14 --end 2025-07-16 --out obs.csv
python score.py aurora_0713_sts_wind.csv obs.csv
```
