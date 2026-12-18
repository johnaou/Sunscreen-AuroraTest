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
| `era5.py` | ERA5 download and Aurora batch builder |
| `forecast.py` | Aurora rollout → forecast CSV |
| `checks/` | Tests for each module |
| `.reference/` | The original v1 Test 1–3 scripts, kept for reference |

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
