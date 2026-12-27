"""Models 3-5 of Part A: FourCastNet SFNO, Pangu-Weather and FuXi, through
NVIDIA Earth2Studio -> benchmark point forecasts.

Same schedule, files and scoring as hindcast.py (Aurora) and aifs_hindcast.py:

    ERA5 (ARCO, 0.25°)  ->  Earth2Studio model, 6-hourly steps to +36 h  ->
    10 m u/v bilinearly interpolated to the stations

All three run on the native ERA5 0.25° grid (721 x 1440, 90 -> -90 N,
0 -> 359.75 E), which is ARCO's own layout, so there is no regridding.

    model   label    inputs                                        input times
    SFNO    sfno     73: 10/100 m wind, t2m, sp, msl, tcwv,        init
                     u v z t q on 13 levels
    Pangu6  pangu6   69: u v z t q on 13 levels, msl, 10 m wind,   init
                     t2m
    FuXi    fuxi     70: u v z t r on 13 levels, t2m, 10 m wind,   init-6h, init
                     msl, tp06

Two inputs are not stored in ARCO and are derived here, the way ERA5 does:
  r     relative humidity on pressure levels (FuXi): from q, t and p, with
        IFS's mixed-phase saturation (water above 0 °C, ice below -23 °C).
  tp06  6-hour precipitation (FuXi): the sum of the 6 hourly ERA5 totals
        ending at that time.

Our own ERA5 reader (not Earth2Studio's ARCO_ERA5) feeds the models, through a
small in-memory data source: the same store and checks as the other models,
inits prepared in background threads while the GPU runs, and the derived
fields above.

Output is 6-hourly (leads 12, 18, 24, 30, 36 h), like AIFS.

Software: its own environment, .venv-e2s (slurm/e2s_setup.sh): Earth2Studio
pins a newer torch than Aurora and onnxruntime-gpu for Pangu/FuXi. Its own code
runs only on an NVIDIA GPU; everything else is plain numpy and tested on a
laptop (checks/check_11_e2s.py).

    python e2s_hindcast.py --prefetch --model sfno                 # login node: weights
    python e2s_hindcast.py --model sfno --split val --limit 2      # smoke test (GPU node)
    MODEL=sfno SPLIT=val sbatch slurm/e2s_hindcast.sbatch          # the year, 8 shards
"""
from __future__ import annotations

import argparse, os, sys, time, traceback
from datetime import datetime, timedelta

import numpy as np

from bench import write_points
from era5_v1p5 import ARCO_PATH, PRESSURE_LEVELS
from hindcast import as_utc, init_schedule, out_path, step_rows, thin_days
from norcal import SPLITS, LEAD_HOURS, read_stations
from points import bilinear_weights

# --model -> (Earth2Studio class in earth2studio.models.px, output label)
MODELS = {"sfno": ("SFNO", "sfno"), "pangu6": ("Pangu6", "pangu6"), "fuxi": ("FuXi", "fuxi")}
MAX_LEAD_H = 36
STEP_H = 6

# Earth2Studio variable name -> ARCO-ERA5 variable (single-level fields)
SFC = {
    "u10m": "10m_u_component_of_wind",
    "v10m": "10m_v_component_of_wind",
    "u100m": "100m_u_component_of_wind",
    "v100m": "100m_v_component_of_wind",
    "t2m": "2m_temperature",
    "sp": "surface_pressure",
    "msl": "mean_sea_level_pressure",
    "tcwv": "total_column_water_vapour",
}
TP = "total_precipitation"  # hourly totals (m), summed into tp06
# pressure-level prefix (Earth2Studio: "u850", "z500", ...) -> ARCO variable
PL = {
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
    "z": "geopotential",
    "t": "temperature",
    "q": "specific_humidity",
    "w": "vertical_velocity",
}
DERIVED_PL = {"r": ("q", "t")}  # relative humidity, from q and t
GRID = (721, 1440)


# ------------------------------------------------------------ inputs (pure) --

def parse_var(name: str):
    """'u850' -> ('u', 850); 'u10m' -> (None, None): single-level."""
    if name in SFC or name == "tp06":
        return None, None
    i = len(name.rstrip("0123456789"))
    prefix, level = name[:i], name[i:]
    if not level or (prefix not in PL and prefix not in DERIVED_PL):
        raise KeyError(f"no ERA5 source for Earth2Studio variable {name!r}")
    if int(level) not in PRESSURE_LEVELS:
        raise KeyError(f"{name!r}: level {level} hPa is not one of the 13 ERA5 levels read here")
    return prefix, int(level)


def relative_humidity(q, t, p_pa):
    """Relative humidity (%) from specific humidity (kg/kg), temperature (K), pressure (Pa).

    ERA5's own definition (IFS Documentation Part IV, section 7.4.2): vapour
    pressure over a saturation pressure that is over water above 0 °C, over
    ice below -23 °C and a quadratic blend between. Not clipped at 100, as
    ERA5's is not.
    """
    q = np.asarray(q, dtype=np.float64); t = np.asarray(t, dtype=np.float64)
    eps = 0.621981  # R_dry / R_vapour
    e = p_pa * q / (eps + (1.0 - eps) * q)
    t0, tice = 273.16, 250.16
    es_w = 611.21 * np.exp(17.502 * (t - t0) / (t - 32.19))
    es_i = 611.21 * np.exp(22.587 * (t - t0) / (t + 0.7))
    alpha = np.clip((t - tice) / (t0 - tice), 0.0, 1.0) ** 2
    return (100.0 * e / (alpha * es_w + (1.0 - alpha) * es_i)).astype(np.float32)


def _t64(t: datetime):
    return np.datetime64(as_utc(t).replace(tzinfo=None), "ns")


def era5_fields(ds, t: datetime, variables) -> np.ndarray:
    """One time of ERA5 as an Earth2Studio input stack: (len(variables), 721, 1440)."""
    t64 = _t64(t)
    parsed = [(v, *parse_var(v)) for v in variables]
    # Read each ARCO pressure-level variable once, at every level any input needs.
    need = {}
    for v, prefix, level in parsed:
        if prefix is None:
            continue
        for p in DERIVED_PL.get(prefix, (prefix,)):
            need.setdefault(p, set()).add(level)
    cubes = {}
    for p, levels in need.items():
        levels = sorted(levels)
        cube = ds[PL[p]].sel(time=t64, level=levels).values.astype(np.float32)
        cubes[p] = {lev: cube[i] for i, lev in enumerate(levels)}

    out = np.empty((len(variables),) + GRID, np.float32)
    for i, (v, prefix, level) in enumerate(parsed):
        if v == "tp06":
            hours = [t64 - np.timedelta64(h, "h") for h in range(6)]
            f = ds[TP].sel(time=hours).values.astype(np.float32).sum(axis=0)
        elif prefix is None:
            f = ds[SFC[v]].sel(time=t64).values.astype(np.float32)
        elif prefix in DERIVED_PL:
            f = relative_humidity(cubes["q"][level], cubes["t"][level], level * 100.0)
        else:
            f = cubes[prefix][level]
        if f.shape != GRID:
            raise ValueError(f"{v}: expected the 0.25° {GRID} grid, got {f.shape}")
        out[i] = f
    bad = [v for v, f in zip(variables, out) if not np.isfinite(f).all()]
    if bad:
        if len(bad) == len(variables):
            raise LookupError(f"ARCO has no data at {t} yet (all NaN)")
        raise ValueError(f"non-finite ERA5 input at {t}: {bad[:5]}")
    return out


def input_times(init: datetime, input_leads) -> list[datetime]:
    """Times the model reads: init + each input lead (FuXi: -6 h and 0 h)."""
    return [init + timedelta(hours=float(L / np.timedelta64(1, "h"))) for L in input_leads]


class CachedSource:
    """An Earth2Studio data source serving prepared ERA5 stacks from memory.

    {naive datetime64[ns]: (V, 721, 1440)}, for the variables in `variables`.
    Called as source(time, variable) -> DataArray [time, variable, lat, lon].
    """

    def __init__(self, variables, stacks: dict):
        self.variables = list(variables)
        self.stacks = stacks
        self.lat = np.linspace(90, -90, GRID[0])
        self.lon = np.arange(GRID[1]) * 0.25

    def __call__(self, time, variable):
        import xarray as xr
        times = np.atleast_1d(np.asarray(time, dtype="datetime64[ns]"))
        variable = list(np.atleast_1d(variable))
        idx = [self.variables.index(v) for v in variable]
        missing = [t for t in times if t not in self.stacks]
        if missing:
            raise KeyError(f"time not prepared: {missing[:3]}")
        data = np.stack([self.stacks[t][idx] for t in times])
        return xr.DataArray(data, dims=["time", "variable", "lat", "lon"],
                            coords={"time": times, "variable": variable, "lat": self.lat, "lon": self.lon})

    async def fetch(self, time, variable):  # the async form of the same protocol
        return self(time, variable)


# ----------------------------------------------------------- outputs (pure) --

def to_numpy(a) -> np.ndarray:
    """torch tensor, CuPy array or numpy -> numpy (float64)."""
    if hasattr(a, "detach"):
        a = a.detach().float().cpu().numpy()
    elif hasattr(a, "get") and not isinstance(a, np.ndarray):
        a = a.get()
    return np.asarray(a, dtype=np.float64)


def unpack(out):
    """One iterator output -> (data, variables, lead hours, lat, lon).

    Earth2Studio 1.0 yields an xarray DataArray; earlier versions a
    (tensor, coords) pair. Either way: dims [..., variable, lat, lon] with a
    single lead time.
    """
    if isinstance(out, tuple):
        data, c = out
        get = lambda k: np.asarray(c[k])
    else:
        data = out.data
        get = lambda k: np.asarray(out.coords[k].values)
    leads = np.atleast_1d(get("lead_time"))
    if len(leads) != 1:
        raise ValueError(f"expected one lead time per step, got {leads}")
    lead_h = float(leads[0] / np.timedelta64(1, "h"))
    return data, [str(v) for v in np.atleast_1d(get("variable"))], lead_h, get("lat"), get("lon")


def output_rows(out, init: datetime, stations, label, weights_cache: dict,
                lead_window=(LEAD_HOURS[0], MAX_LEAD_H)) -> tuple[list[dict], float]:
    """One model step -> point-forecast rows ([] outside the lead window), and its lead."""
    data, variables, lead, lat, lon = unpack(out)
    if not (lead_window[0] <= lead <= lead_window[1]):
        return [], lead
    if "w" not in weights_cache:
        weights_cache["w"] = bilinear_weights(lat, lon, [s["lat"] for s in stations], [s["lon"] for s in stations])
    w = weights_cache["w"]
    iu, iv = variables.index("u10m"), variables.index("v10m")
    shape = data.shape
    flat = data.reshape((-1,) + tuple(shape[-3:]))[0]  # first (only) time / member
    u = w.apply(to_numpy(flat[iu]))
    v = w.apply(to_numpy(flat[iv]))
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ValueError(f"non-finite 10 m wind at the stations, lead {lead:g} h")
    valid = as_utc(init) + timedelta(hours=lead)
    return step_rows(u, v, stations, as_utc(init), valid, label), lead


# ------------------------------------------------------------- model (GPU) --

def coord(sig, name):
    """input_coords() entry, for both the OrderedDict (<1.0) and DataArray (1.0) APIs."""
    return np.asarray(sig[name]) if isinstance(sig, dict) else np.asarray(sig.coords[name].values)


def load_model(model: str, device: str = "cuda"):
    import earth2studio.models.px as px
    import torch
    if device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device))  # ONNX sessions (Pangu, FuXi) pick this up
    cls = getattr(px, MODELS[model][0])
    return cls.load_model(cls.load_default_package()).to(device)


def forecast_rows(model, source, init: datetime, stations, device: str, label: str):
    """Run one forecast to +36 h from `source`. Returns (rows, seconds in the model)."""
    from earth2studio.data import fetch_data
    t0 = time.time()
    sig = model.input_coords()
    x = fetch_data(source, time=np.array([_t64(init)]), variable=coord(sig, "variable"),
                   lead_time=coord(sig, "lead_time"), device=device)
    it = model.create_iterator(*x) if isinstance(x, tuple) else model.create_iterator(x)
    rows, cache = [], {}
    try:
        # Whether the first output is the initial state (<1.0) or +6 h (1.0),
        # the lead of every output is read from its coordinates.
        for out in it:
            r, lead = output_rows(out, init, stations, label, cache)
            rows += r
            if lead >= MAX_LEAD_H:
                break
    finally:
        it.close()
    return rows, time.time() - t0


def prefetch(models):
    """Login node: download each model's weights (Earth2Studio caches them)."""
    import earth2studio.models.px as px
    for m in models:
        t0 = time.time()
        cls = getattr(px, MODELS[m][0])
        model = cls.load_model(cls.load_default_package())
        sig = model.input_coords()
        print(f"{m}: weights cached in {time.time() - t0:.0f} s; {len(coord(sig, 'variable'))} input variables, "
              f"input leads {coord(sig, 'lead_time').astype('timedelta64[h]').tolist()}", flush=True)
        # every input must be readable from ERA5 here, or the hindcast would fail later
        for v in coord(sig, "variable"):
            parse_var(str(v))
        del model


def main():
    ap = argparse.ArgumentParser(description="Earth2Studio (SFNO / Pangu6 / FuXi) hindcasts -> NorCal point forecasts.")
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--split", default="val", choices=list(SPLITS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stations", default="norcal_stations.csv")
    ap.add_argument("--out-dir", default="data/forecasts")
    ap.add_argument("--label", help="output label (default: the model's)")
    ap.add_argument("--limit", type=int, help="stop after this many new inits (smoke test)")
    ap.add_argument("--shard", default="0/1", help="K/N: every N-th init of the schedule from K")
    ap.add_argument("--time-budget-min", type=float, help="stop starting new inits after this many minutes")
    ap.add_argument("--fetch-workers", type=int, default=6,
                    help="inits prepared in parallel; ~0.3 GB RAM per input time")
    ap.add_argument("--every", type=int, default=1,
                    help="run only every N-th day of the schedule (both inits of that day); 1 = all")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--prefetch", action="store_true", help="cache the model's weights, then exit")
    args = ap.parse_args()
    label = args.label or MODELS[args.model][1]

    if args.prefetch:
        prefetch([args.model])
        return

    stations = read_stations(args.stations)
    sched = thin_days(init_schedule(args.split), args.every)
    k, n = (int(x) for x in args.shard.split("/"))
    mine = [t for t in sched[k::n] if not os.path.exists(out_path(args.out_dir, t, label))]
    print(f"{args.model} {args.split}: {len(sched)} inits, this shard ({k}/{n}) has {len(mine)} to do", flush=True)
    if args.dry_run or not mine:
        return
    if args.limit:
        mine = mine[:args.limit]

    import xarray as xr
    start = time.time()
    ds = xr.open_zarr(ARCO_PATH, chunks=None, storage_options={"token": "anon"})
    model = load_model(args.model, args.device)
    sig = model.input_coords()
    variables = [str(v) for v in coord(sig, "variable")]
    in_leads = coord(sig, "lead_time")
    print(f"ERA5 + {args.model} ready in {time.time() - start:.0f} s "
          f"({len(variables)} inputs, {len(in_leads)} input time(s))", flush=True)

    # As in aifs_hindcast.py: several inits read from ERA5 in background
    # threads while the GPU runs the current one.
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=args.fetch_workers)

    def fetch(t):
        t0 = time.time()
        stacks = {_t64(tt): era5_fields(ds, tt, variables) for tt in input_times(t, in_leads)}
        return CachedSource(variables, stacks), time.time() - t0

    queue = deque(pool.submit(fetch, t) for t in mine[:args.fetch_workers])
    next_i = len(queue)
    done = failed = 0
    per_init = []
    for t in mine:
        if args.time_budget_min and (time.time() - start) / 60 + (np.mean(per_init) / 60 if per_init else 0) > args.time_budget_min:
            print("time budget reached; stopping cleanly (re-run to continue)", flush=True)
            break
        t_init = time.time()
        fut = queue.popleft()
        if next_i < len(mine):
            queue.append(pool.submit(fetch, mine[next_i])); next_i += 1
        try:
            source, t_fetch = fut.result()
            rows, t_model = forecast_rows(model, source, t, stations, args.device, label)
            if not rows:
                raise ValueError("no output in the 12-36 h window")
            write_points(rows, out_path(args.out_dir, t, label))
            per_init.append(time.time() - t_init)
            done += 1
            print(f"{t:%Y-%m-%d %HZ}  {len(rows)} rows  fetch {t_fetch:5.1f} s  model {t_model:5.1f} s", flush=True)
        except Exception as e:
            failed += 1
            print(f"{t:%Y-%m-%d %HZ}  FAILED: {e!r}", flush=True)
            traceback.print_exc()
    pool.shutdown(wait=False, cancel_futures=True)

    if per_init:
        print(f"\n{done} inits, {np.mean(per_init):.0f} s each on average.")
    if args.device.startswith("cuda"):
        import torch
        print(f"peak GPU memory (torch): {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB allocated "
              f"(of {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB)", flush=True)
    if failed:
        print(f"{failed} inits failed (see above); re-run to retry.")
        sys.exit(1)


if __name__ == "__main__":
    main()
