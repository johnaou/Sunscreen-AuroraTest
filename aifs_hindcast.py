"""ECMWF AIFS Single 1.1 hindcasts at every NorCal station -> benchmark point forecasts.

The second model of Part A. Same schedule, files and scoring as hindcast.py
(Aurora); only the model and its input/output grid differ.

    ERA5 (ARCO, 0.25°) at init-6h and init  ->  regrid to N320  ->
    AIFS Single 1.1, 6-hourly steps to +36 h  ->  10 m u/v at the stations

Why 1.1 and not 2.0: AIFS 2.0 (May 2026) added ocean-wave inputs, six of which
(the period-band wave heights h1012 ... h2530) are not in ERA5. Every 1.1 input
is an ERA5 field. 1.1 was pre-trained on ERA5 1979-2022 and fine-tuned on IFS
operational analyses 2016-2022, so the 2025/2026 benchmark years are unseen;
starting it from ERA5 rather than an IFS analysis is a small shift in input
(both are IFS-family analyses), the same choice Aurora gets.

Output is 6-HOURLY (leads 12, 18, 24, 30, 36 h): AIFS has no sub-step output.
bench.py's common sample matches multi-lead models on lead, so a report with
AIFS in it scores every multi-lead model at those five leads only. Leave AIFS
out of a report to compare the hourly models on every hour.

Software: AIFS pins an older stack than Aurora (anemoi-inference 0.6.3,
anemoi-models 0.5.0, flash-attention), so it gets its own environment,
.venv-aifs, built by slurm/aifs_setup.sh. Its own code runs only on an NVIDIA
GPU; everything else here is plain numpy and tested on a laptop
(checks/check_10_aifs.py).

    python aifs_hindcast.py --prefetch                    # login node: checkpoint + regrid matrices
    python aifs_hindcast.py --split val --limit 2         # smoke test (GPU node)
    SPLIT=val sbatch slurm/aifs_hindcast.sbatch           # the year, 8 shards
"""
from __future__ import annotations

import argparse, os, sys, time, traceback
from datetime import datetime, timedelta

import numpy as np

from bench import write_points
from era5_v1p5 import ARCO_PATH, PRESSURE_LEVELS
from hindcast import as_utc, init_schedule, out_path, step_rows, thin_days
from norcal import SPLITS, LEAD_HOURS, read_stations
from points import triangle_weights

MODEL_LABEL = "aifs11"
CHECKPOINT = {"huggingface": "ecmwf/aifs-single-1.1"}
MAX_LEAD_H = 36
HISTORY = timedelta(hours=6)

# AIFS 1.1 input name -> ARCO-ERA5 variable. The notebook's open-data names
# (sot/vsw soil, gh heights) are already converted here: ERA5 stores
# geopotential itself, and AIFS 1.1 calls the soil fields stl1/2, swvl1/2.
SFC = {
    "10u": "10m_u_component_of_wind",
    "10v": "10m_v_component_of_wind",
    "2d": "2m_dewpoint_temperature",
    "2t": "2m_temperature",
    "msl": "mean_sea_level_pressure",
    "skt": "skin_temperature",
    "sp": "surface_pressure",
    "tcw": "total_column_water",
    "lsm": "land_sea_mask",
    "z": "geopotential_at_surface",
    "slor": "slope_of_sub_gridscale_orography",
    "sdor": "standard_deviation_of_orography",
    "stl1": "soil_temperature_level_1",
    "stl2": "soil_temperature_level_2",
    "swvl1": "volumetric_soil_water_layer_1",
    "swvl2": "volumetric_soil_water_layer_2",
}
PL = {
    "z": "geopotential",
    "t": "temperature",
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
    "w": "vertical_velocity",
    "q": "specific_humidity",
}
LEVELS = PRESSURE_LEVELS  # the same 13 levels as Aurora: 50 ... 1000 hPa


# ------------------------------------------------------------ inputs (pure) --

def era5_state(ds, t: datetime) -> dict[str, np.ndarray]:
    """One time of ERA5, as AIFS-named 0.25° fields: {name: (721, 1440)}.

    ARCO is already in AIFS's input layout (latitude 90 -> -90, longitude
    0 -> 359.75), so unlike the open-data notebook there is no roll.
    """
    t64 = np.datetime64(t.replace(tzinfo=None))
    out = {k: ds[v].sel(time=t64).values.astype(np.float32) for k, v in SFC.items()}
    for k, v in PL.items():
        cube = ds[v].sel(time=t64, level=LEVELS).values.astype(np.float32)
        for i, lev in enumerate(LEVELS):
            out[f"{k}_{lev}"] = cube[i]
    for k, f in out.items():
        if f.shape != (721, 1440):
            raise ValueError(f"{k}: expected the 0.25° (721, 1440) grid, got {f.shape}")
    if np.isnan(out["2t"]).all():
        raise LookupError(f"ARCO has no data at {t} yet (all NaN)")
    return out


def regrid_n320(field: np.ndarray) -> np.ndarray:
    """0.25° lat/lon -> N320 reduced Gaussian, as in ECMWF's AIFS notebook."""
    import earthkit.regrid as ekr
    return ekr.interpolate(field, {"grid": (0.25, 0.25)}, {"grid": "N320"})


def input_state(ds, init: datetime, regrid=regrid_n320) -> dict:
    """AIFS input: {"date", "fields": {name: (2, n_points)}} for [init-6h, init]."""
    states = [era5_state(ds, init - HISTORY), era5_state(ds, init)]
    fields = {k: np.stack([regrid(s[k]) for s in states]) for k in states[0]}
    return {"date": init.replace(tzinfo=None), "fields": fields}


# ----------------------------------------------------------- outputs (pure) --

def state_rows(state, init: datetime, stations, weights, label=MODEL_LABEL,
               lead_window=(LEAD_HOURS[0], MAX_LEAD_H)) -> list[dict]:
    """One AIFS output state -> point-forecast rows ([] outside the lead window)."""
    valid = as_utc(state["date"])
    lead = (valid - init).total_seconds() / 3600.0
    if not (lead_window[0] <= lead <= lead_window[1]):
        return []
    u = weights.apply(np.asarray(state["fields"]["10u"], dtype=np.float64))
    v = weights.apply(np.asarray(state["fields"]["10v"], dtype=np.float64))
    return step_rows(u, v, stations, init, valid, label)


# ------------------------------------------------------------- model (GPU) --

def load_runner(device: str = "cuda"):
    # Memory: chunk the mapper (ECMWF's suggested settings); overridable.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("ANEMOI_INFERENCE_NUM_CHUNKS", "16")
    from anemoi.inference.runners.simple import SimpleRunner
    return SimpleRunner(CHECKPOINT, device=device)


def forecast_rows(runner, state_in, init: datetime, stations, label=MODEL_LABEL):
    """Run one forecast to +36 h. Returns (rows, seconds in the model)."""
    t0 = time.time()
    rows, weights = [], None
    for state in runner.run(input_state=state_in, lead_time=MAX_LEAD_H):
        if weights is None:
            weights = triangle_weights(state["latitudes"], state["longitudes"],
                                       [s["lat"] for s in stations], [s["lon"] for s in stations])
        rows += state_rows(state, init, stations, weights, label)
    return rows, time.time() - t0


def prefetch():
    """Login node: download the checkpoint and the N320 regridding matrices."""
    from huggingface_hub import hf_hub_download, list_repo_files
    t0 = time.time()
    repo = CHECKPOINT["huggingface"]
    for f in list_repo_files(repo):
        if f.endswith(".ckpt"):
            path = hf_hub_download(repo_id=repo, filename=f)
            print(f"cached {f} ({os.path.getsize(path) / 2**30:.2f} GiB) -> {path}")
    regrid_n320(np.zeros((721, 1440), np.float32))
    print(f"N320 regridding matrix cached; prefetch took {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser(description="AIFS Single 1.1 hindcasts -> NorCal point forecasts.")
    ap.add_argument("--split", default="val", choices=list(SPLITS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stations", default="norcal_stations.csv")
    ap.add_argument("--out-dir", default="data/forecasts")
    ap.add_argument("--label", default=MODEL_LABEL)
    ap.add_argument("--limit", type=int, help="stop after this many new inits (smoke test)")
    ap.add_argument("--shard", default="0/1", help="K/N: every N-th init of the schedule from K")
    ap.add_argument("--time-budget-min", type=float, help="stop starting new inits after this many minutes")
    ap.add_argument("--fetch-workers", type=int, default=6,
                    help="inits prepared in parallel (download + regrid); ~1.5 GB RAM each")
    ap.add_argument("--every", type=int, default=1,
                    help="run only every N-th day of the schedule (both inits of that day); 1 = all")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--prefetch", action="store_true", help="cache checkpoint + regrid matrices, then exit")
    args = ap.parse_args()

    if args.prefetch:
        prefetch()
        return

    stations = read_stations(args.stations)
    sched = thin_days(init_schedule(args.split), args.every)
    k, n = (int(x) for x in args.shard.split("/"))
    mine = [t for t in sched[k::n] if not os.path.exists(out_path(args.out_dir, t, args.label))]
    print(f"{args.split}: {len(sched)} inits, this shard ({k}/{n}) has {len(mine)} to do", flush=True)
    if args.dry_run or not mine:
        return
    if args.limit:
        mine = mine[:args.limit]

    import xarray as xr
    start = time.time()
    ds = xr.open_zarr(ARCO_PATH, chunks=None, storage_options={"token": "anon"})
    runner = load_runner(args.device)
    print(f"ERA5 + AIFS ready in {time.time() - start:.0f} s", flush=True)

    # As in hindcast.py: build the next init's input (download + regrid) in a
    # background thread while the GPU runs this one.
    # The first FarmShare run: 51 s to fetch + regrid, 6 s in the model. So
    # keep several inits in preparation at once, or the GPU idles 90 % of the time.
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=args.fetch_workers)

    def fetch(t):
        t0 = time.time()
        return input_state(ds, t), time.time() - t0

    queue = deque(pool.submit(fetch, t) for t in mine[:args.fetch_workers])
    next_i = len(queue)
    done = failed = 0
    per_init = []
    for i, t in enumerate(mine):
        if args.time_budget_min and (time.time() - start) / 60 + (np.mean(per_init) / 60 if per_init else 0) > args.time_budget_min:
            print("time budget reached; stopping cleanly (re-run to continue)", flush=True)
            break
        t_init = time.time()
        fut = queue.popleft()
        if next_i < len(mine):
            queue.append(pool.submit(fetch, mine[next_i])); next_i += 1
        try:
            state_in, t_fetch = fut.result()
            rows, t_model = forecast_rows(runner, state_in, t, stations, args.label)
            if not rows:
                raise ValueError("no output state in the 12-36 h window")
            write_points(rows, out_path(args.out_dir, t, args.label))
            per_init.append(time.time() - t_init)
            done += 1
            print(f"{t:%Y-%m-%d %HZ}  {len(rows)} rows  fetch+regrid {t_fetch:5.1f} s  model {t_model:5.1f} s", flush=True)
        except Exception as e:
            failed += 1
            print(f"{t:%Y-%m-%d %HZ}  FAILED: {e!r}", flush=True)
            traceback.print_exc()
    pool.shutdown(wait=False, cancel_futures=True)

    if per_init:
        print(f"\n{done} inits, {np.mean(per_init):.0f} s each on average.")
    if args.device.startswith("cuda"):
        import torch
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB allocated "
              f"(of {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB)", flush=True)
    if failed:
        print(f"{failed} inits failed (see above); re-run to retry.")
        sys.exit(1)


if __name__ == "__main__":
    main()
