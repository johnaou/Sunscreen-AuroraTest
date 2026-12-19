"""Operational NWP baselines: NOAA HRRR (3 km) and GFS (0.25°) at every NorCal station.

These are the forecasts people actually use, so they are the reference the
fine-tuned AI models have to beat (or at least approach). They are scored
exactly like the AI models: same init schedule (00 and 12 UTC), same leads,
same station interpolation, same output format as hindcast.py.

Data: dynamical.org's analysis-ready Zarr archives of NOAA's operational runs,
anonymous HTTPS, CC-BY-4.0 ("NOAA NWS NCEP data processed by dynamical.org").
Each Zarr chunk holds one init with all its lead times over a spatial tile, so
one init over NorCal is a handful of chunks, not a national GRIB file.

    hrrr  noaa/hrrr/forecast-48-hour   inits from 2018-07, leads 0-48 h hourly
    gfs   noaa/gfs/forecast            inits from 2021-05, leads 0-120 h hourly

HRRR WINDS ARE GRID-RELATIVE. Its u/v are along the Lambert conformal grid's
x/y axes, which in NorCal are rotated ~15° from east/north (the rotation is
cone * (lon - central meridian), and NorCal is ~25° west of -97.5°). They are
rotated to earth-relative at each station before anything is written; skipping
this would bias every HRRR direction by ~15°. GFS u/v are already eastward /
northward.

    python nwp_baseline.py --model hrrr --split val --limit 2   # try it
    python nwp_baseline.py --model gfs --split val               # full year (resumable)
    python nwp_baseline.py --model hrrr --split test --workers 8

Output: data/forecasts/<model>/<year>/<init>.csv.gz, read by bench.py and
calibrate.py like every other model. Runs fine on a laptop: no GPU, only
download time (roughly 5-15 s per init per model with a few workers).
"""
from __future__ import annotations

import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

import numpy as np

from bench import write_points
from hindcast import init_schedule, out_path, step_rows, MAX_LEAD_H
from norcal import SPLITS, read_stations
from points import axis_weights

ARCHIVES = {
    "hrrr": "https://data.dynamical.org/noaa/hrrr/forecast-48-hour/latest.zarr",
    "gfs": "https://data.dynamical.org/noaa/gfs/forecast/latest.zarr",
}
LEADS = list(range(1, MAX_LEAD_H + 1))  # same leads as the Aurora hindcasts
MARGIN = 3                              # grid cells kept around the stations


# ------------------------------------------------------- HRRR wind rotation --

def grid_east_vectors(crs, lat, lon, eps_deg=0.01):
    """Unit vector pointing true east, in grid (x, y) components, at each point.

    Found numerically with pyproj (project a point and a point slightly east of
    it) rather than from the closed-form Lambert formula, so it is right for
    whatever projection the archive declares.
    """
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    x0, y0 = tr.transform(lon, lat)
    x1, y1 = tr.transform(lon + eps_deg, lat)
    dx, dy = np.asarray(x1) - x0, np.asarray(y1) - y0
    norm = np.hypot(dx, dy)
    return dx / norm, dy / norm


def grid_to_earth(u_grid, v_grid, ex, ey):
    """Grid-relative (u, v) -> eastward, northward.

    (ex, ey) is true east in grid components. The projection is conformal
    (angles preserved), so true north is (-ey, ex), and the earth components
    are the projections of the grid vector onto those two directions.
    """
    u_e = u_grid * ex + v_grid * ey
    v_n = -u_grid * ey + v_grid * ex
    return u_e, v_n


# ------------------------------------------------------------- the archives --

class Archive:
    """One model's archive, cut to the stations, with interpolation set up once."""

    def __init__(self, model: str, stations, url: str | None = None):
        import xarray as xr
        self.model = model
        self.ds = xr.open_zarr(url or ARCHIVES[model], decode_timedelta=True)
        self.version = self.ds.attrs.get("dataset_version", "?")
        lat = np.array([s["lat"] for s in stations])
        lon = np.array([s["lon"] for s in stations])

        lead_h = self.ds.lead_time.values / np.timedelta64(1, "h")
        idx = {int(round(h)): i for i, h in enumerate(lead_h)}
        missing = [h for h in LEADS if h not in idx]
        if missing:
            raise ValueError(f"{model}: archive lacks leads {missing}")
        self.lead_idx = [idx[h] for h in LEADS]

        if model == "hrrr":
            from pyproj import CRS, Transformer
            crs = CRS.from_wkt(self.ds.spatial_ref.attrs["crs_wkt"])
            px, py = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
            yname, xname = "y", "x"
            self.rotate = grid_east_vectors(crs, lat, lon)
        else:
            px, py = lon, lat
            yname, xname = "latitude", "longitude"
            self.rotate = None

        y_all, x_all = self.ds[yname].values, self.ds[xname].values
        ys = self._cut(y_all, py)
        xs = self._cut(x_all, px)
        self.isel = {yname: ys, xname: xs}
        self.weights = axis_weights(y_all[ys], x_all[xs], py, px)

    @staticmethod
    def _cut(axis, values):
        """Index slice of `axis` covering `values` plus MARGIN cells each side."""
        asc = axis[0] < axis[-1]
        pos = np.searchsorted(axis if asc else -axis, values if asc else -np.asarray(values))
        lo, hi = max(int(pos.min()) - MARGIN, 0), min(int(pos.max()) + MARGIN, len(axis))
        return slice(lo, hi)

    def has_init(self, init: datetime) -> bool:
        return np.datetime64(init.replace(tzinfo=None), "ns") in self.ds.init_time.values

    def station_uv(self, init: datetime):
        """(n_leads, n_stations) earth-relative u and v at the stations."""
        t = np.datetime64(init.replace(tzinfo=None), "ns")
        sub = (self.ds[["wind_u_10m", "wind_v_10m"]].sel(init_time=t)
               .isel(lead_time=self.lead_idx, **self.isel).load())
        u = np.stack([self.weights.apply(f) for f in sub.wind_u_10m.values])
        v = np.stack([self.weights.apply(f) for f in sub.wind_v_10m.values])
        if self.rotate is not None:
            u, v = grid_to_earth(u, v, *self.rotate)
        return u, v


def init_rows(arch: Archive, init: datetime, stations) -> list[dict]:
    u, v = arch.station_uv(init)
    rows = []
    for k, lead in enumerate(LEADS):
        ok = np.isfinite(u[k]) & np.isfinite(v[k])
        if not ok.any():  # lead not produced (short or failed run)
            continue
        st = [s for s, g in zip(stations, ok) if g]
        rows += step_rows(u[k][ok], v[k][ok], st, init, init + timedelta(hours=lead), arch.model)
    if not rows:
        raise ValueError("no finite values: init missing from the archive")
    return rows


def main():
    ap = argparse.ArgumentParser(description="HRRR / GFS baselines -> NorCal point forecasts.")
    ap.add_argument("--model", required=True, choices=list(ARCHIVES))
    ap.add_argument("--split", default="val", choices=list(SPLITS))
    ap.add_argument("--stations", default="norcal_stations.csv")
    ap.add_argument("--out-dir", default="data/forecasts")
    ap.add_argument("--workers", type=int, default=6, help="inits downloaded in parallel")
    ap.add_argument("--limit", type=int, help="stop after this many new inits")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    stations = read_stations(args.stations)
    sched = init_schedule(args.split)
    pending = [t for t in sched if not os.path.exists(out_path(args.out_dir, t, args.model))]
    print(f"{args.model} {args.split}: {len(sched)} inits, {len(pending)} pending", flush=True)
    if args.limit:
        pending = pending[:args.limit]
    if args.dry_run or not pending:
        return

    start = time.time()
    arch = Archive(args.model, stations)
    absent = [t for t in pending if not arch.has_init(t)]
    pending = [t for t in pending if arch.has_init(t)]
    print(f"archive {ARCHIVES[args.model]} (version {arch.version}) open in {time.time() - start:.0f} s; "
          f"{len(absent)} inits not in the archive", flush=True)
    for t in absent:
        print(f"  absent: {t:%Y-%m-%d %HZ}")

    def job(t):
        rows = init_rows(arch, t, stations)
        write_points(rows, out_path(args.out_dir, t, args.model))
        return len(rows)

    done = failed = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(job, t): t for t in pending}
        for f in as_completed(futs):
            t = futs[f]
            try:
                n = f.result()
                done += 1
                if done % 25 == 0 or done == len(pending):
                    rate = (time.time() - start) / done
                    print(f"{done}/{len(pending)}  last {t:%Y-%m-%d %HZ} ({n} rows)  "
                          f"{rate:.1f} s/init, ~{(len(pending) - done) * rate / 60:.0f} min left", flush=True)
            except Exception as e:  # one bad init must not stop the year
                failed += 1
                print(f"{t:%Y-%m-%d %HZ}  FAILED: {e!r}", flush=True)
    print(f"{done} written, {failed} failed, {len(absent)} absent from the archive "
          f"in {(time.time() - start) / 60:.1f} min. Re-run to retry failures.")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
