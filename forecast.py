"""Module 3 -- roll Aurora forward and extract a wind forecast CSV for a point.

Structure, and why:

    acquire  ->  build  ->  ROLL  ->  extract  ->  CSV
    (era5.py)  (era5.py)  (here)     (here)

`acquire` and `build` live in era5.py because they are the source-specific half
(ERA5 vs IFS-HRES, core vs v1.5 variable sets). Everything here is source-
agnostic: any Batch, any Aurora checkpoint.

Inside this file there is a second, more important split. `extract_rows` is a
PURE function over numpy arrays -- no torch, no model, no Batch -- and the
rollout loop is a thin wrapper around it. The rollout is slow, needs a 40 GB
GPU and a 5 GB checkpoint, and is essentially untestable; the extraction is
where grid indexing, longitude frames and timestamps go wrong. Keeping them
apart is what lets checks/check_03_forecast.py verify the risky half in
milliseconds on a synthetic grid.

The CSV it writes is exactly what score.parse_forecast expects.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone

import numpy as np

from wind import wind_from_uv

# --------------------------------------------------------------------------- #
# Site / window configuration
# --------------------------------------------------------------------------- #
SITE_NAME = "Alexander Valley / Geyserville"
SITE_LAT = 38.6230932
SITE_LON = -122.8856340

# Santa Rosa airport ASOS -- where the machine-readable observations come from.
# It is 14.8 km from the site and, at both 0.25 and 0.1 degrees, falls in a
# DIFFERENT grid cell. So "the site cell" is ambiguous and the verification
# point has to be an argument rather than a constant.
STS_LAT = 38.5037
STS_LON = -122.8110

VERIFY_POINTS = {"site": (SITE_LAT, SITE_LON), "sts": (STS_LAT, STS_LON)}

# Half-width of the extracted box. 0.5 deg is a few cells on the 0.25 grid and
# comfortably contains both the site and STS, so one rollout serves both -- which
# matters a great deal when a rollout costs hours of CPU.
DEFAULT_HALF_DEG = 0.5

# Issue one day prior to deployment and roll far enough to blanket 7/14-7/15.
# The 7/14 valid times then sit at ~12-30 h lead, which is the day-ahead use
# case. For a CONSTANT ~24 h lead across both days, add a second init on 7/14.
INIT_DATE = "2025-07-13"
INIT_HOUR_UTC = 12       # 05:00 PDT
HORIZON_HOURS = 60

FORECAST_FIELDS = ["model", "lead_hours", "valid_time_utc", "lat", "lon",
                   "is_site_cell", "speed_ms", "dir_deg_from"]


# --------------------------------------------------------------------------- #
# Longitude frames
# --------------------------------------------------------------------------- #
# ERA5 and Aurora grids run 0..360. Site coordinates, observations and anything
# a human reads run -180..180. An unconverted longitude does not crash -- it
# quietly selects a cell on the far side of the planet -- so the frame is part
# of every variable name below.

def to_lon360(lon):
    """Signed longitude (-180..180) -> grid frame (0..360)."""
    return lon % 360.0


def to_lon180(lon360):
    """Grid frame (0..360) -> signed longitude (-180..180)."""
    return ((lon360 + 180.0) % 360.0) - 180.0


# --------------------------------------------------------------------------- #
# Time
# --------------------------------------------------------------------------- #
def as_utc(t) -> datetime:
    """Normalise Aurora's assorted time types to a tz-aware UTC datetime.

    Batch metadata hands back np.datetime64 or a naive datetime depending on
    how the batch was built. score.join_obs subtracts these from tz-aware
    observation timestamps, and mixing the two raises TypeError -- so every
    timestamp is made aware here, at the one place they all pass through.
    """
    if isinstance(t, np.datetime64):
        t = t.astype("datetime64[s]").astype(datetime)
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t


# --------------------------------------------------------------------------- #
# Grid geometry
# --------------------------------------------------------------------------- #
def box_masks(lat, lon360, center_lat, center_lon360, half=DEFAULT_HALF_DEG):
    """Boolean masks selecting a +/- `half` degree box around a point."""
    lat_mask = (lat >= center_lat - half) & (lat <= center_lat + half)
    lon_mask = (lon360 >= center_lon360 - half) & (lon360 <= center_lon360 + half)
    if not lat_mask.any() or not lon_mask.any():
        raise ValueError(
            "extraction box does not intersect the grid -- check the coordinates "
            f"and the longitude frame (grid lat {lat.min():.2f}..{lat.max():.2f}, "
            f"lon {lon360.min():.2f}..{lon360.max():.2f})")
    return lat_mask, lon_mask


def nearest_index(lat, lon360, target_lat, target_lon360):
    """Indices of the single grid cell closest to a point.

    argmin on the absolute difference, which is indifferent to the fact that
    ERA5 latitude descends from +90. Any arithmetic that assumes ascending
    order would silently pick the wrong hemisphere's neighbour.
    """
    return int(np.abs(lat - target_lat).argmin()), int(np.abs(lon360 - target_lon360).argmin())


# --------------------------------------------------------------------------- #
# Extraction -- the pure, testable half
# --------------------------------------------------------------------------- #
def extract_rows(u, v, lat, lon360, *, valid_time, lead_hours, label,
                 target_lat, target_lon, center_lat=None, center_lon=None,
                 half=DEFAULT_HALF_DEG) -> list[dict]:
    """One forecast step's 10 m winds -> one row per grid cell in the box.

    `target_*` is the point being verified and decides which row carries
    is_site_cell=1. `center_*` is where the box sits, and defaults to the
    target; pass both when they differ (forecasting the deployment site while
    verifying against a station 15 km away).

    Longitudes arrive in the grid frame and leave in the signed frame.
    """
    if center_lat is None:
        center_lat = target_lat
    if center_lon is None:
        center_lon = target_lon

    lat_mask, lon_mask = box_masks(lat, lon360, center_lat, to_lon360(center_lon), half)
    lat_idx = np.flatnonzero(lat_mask)
    lon_idx = np.flatnonzero(lon_mask)

    iy0, ix0 = nearest_index(lat, lon360, target_lat, to_lon360(target_lon))

    # Position of the target cell WITHIN the box, as integers. Comparing indices
    # rather than rounded floats makes the flag exact and makes it impossible to
    # tag two cells at once.
    box_iy = np.flatnonzero(lat_idx == iy0)
    box_ix = np.flatnonzero(lon_idx == ix0)
    if box_iy.size == 0 or box_ix.size == 0:
        raise ValueError(
            f"target ({target_lat}, {target_lon}) falls outside the +/-{half} deg box "
            f"centred on ({center_lat}, {center_lon}). Widen --half or recentre. "
            "Returning unflagged rows instead would leave score.py with zero site "
            "cells and an empty metrics table, which looks like a result.")
    site_iy, site_ix = int(box_iy[0]), int(box_ix[0])

    box_u = u[np.ix_(lat_mask, lon_mask)]
    box_v = v[np.ix_(lat_mask, lon_mask)]
    # Straight through module 0 -- the scorer derives direction with the same
    # function, so the two sides agree by construction rather than by luck.
    speed, direction = wind_from_uv(box_u, box_v)

    valid = as_utc(valid_time)
    box_lat = lat[lat_mask]
    box_lon = to_lon180(lon360[lon_mask])

    rows = []
    for iy, la in enumerate(box_lat):
        for ix, lo in enumerate(box_lon):
            rows.append({
                "model": label,
                "lead_hours": round(float(lead_hours), 2),
                "valid_time_utc": valid.isoformat(),
                "lat": round(float(la), 4),
                "lon": round(float(lo), 4),
                "is_site_cell": int(iy == site_iy and ix == site_ix),
                "speed_ms": round(float(speed[iy, ix]), 3),
                "dir_deg_from": round(float(direction[iy, ix]), 1),
            })
    return rows


def flag_site_cell(rows, target_lat, target_lon) -> list[dict]:
    """Re-point is_site_cell at a different location, in place, on existing rows.

    A rollout costs hours of CPU; re-deciding which cell you are verifying
    against should cost milliseconds. The box already contains both the site and
    STS, so this turns one expensive run into two forecasts.
    """
    cells = {(r["lat"], r["lon"]) for r in rows}
    best = min(cells, key=lambda c: (c[0] - target_lat) ** 2 + (c[1] - target_lon) ** 2)
    for r in rows:
        r["is_site_cell"] = int((r["lat"], r["lon"]) == best)
    return rows


def write_forecast(rows, path):
    """Write forecast rows as the CSV score.parse_forecast reads."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FORECAST_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return path


# --------------------------------------------------------------------------- #
# Rollout -- the thin wrapper around the slow part
# --------------------------------------------------------------------------- #
def run_forecast(model, batch, *, steps, target_lat, target_lon,
                 center_lat=None, center_lon=None, fine_lead_times=None,
                 half=DEFAULT_HALF_DEG, device="cpu", label="") -> list[dict]:
    """Roll `model` forward and return extracted rows for every step.

    `steps` counts MAIN (6 h) steps. For hourly output pass
    fine_lead_times=[1,2,3,4,5,6] and rollout yields one Batch per sub-step.
    """
    # Imported here so that extract_rows and the geometry helpers can be used --
    # and tested -- without pulling in torch or a checkpoint.
    import torch
    from aurora import rollout

    # Read the grid off the original float64 metadata, before any dtype change.
    lat = batch.metadata.lat.detach().cpu().numpy()
    lon360 = batch.metadata.lon.detach().cpu().numpy()

    model = model.to(device)
    model.eval()
    # MPS has no float64 and Aurora runs in float32 anyway, so cast off-CPU.
    if device != "cpu":
        batch = batch.type(torch.float32)
    batch = batch.to(device)

    base_time = as_utc(batch.metadata.time[0])
    rows = []

    with torch.inference_mode():
        for pred in rollout(model, batch, steps=steps, fine_lead_times=fine_lead_times):
            # Valid time comes from the prediction's OWN metadata and lead is
            # derived from it. Assuming "step x 6 h" silently mislabels every
            # row the moment fine_lead_times is in play.
            valid = as_utc(pred.metadata.time[0])
            lead_h = (valid - base_time).total_seconds() / 3600.0

            u = pred.surf_vars["10u"][0, 0].float().cpu().numpy()
            v = pred.surf_vars["10v"][0, 0].float().cpu().numpy()

            step_rows = extract_rows(
                u, v, lat, lon360, valid_time=valid, lead_hours=lead_h, label=label,
                target_lat=target_lat, target_lon=target_lon,
                center_lat=center_lat, center_lon=center_lon, half=half)
            rows.extend(step_rows)

            site = next(r for r in step_rows if r["is_site_cell"] == 1)
            speeds = [r["speed_ms"] for r in step_rows]
            print(f"[{label}] +{lead_h:5.1f}h  {valid:%Y-%m-%d %H:%M}Z  "
                  f"target {site['speed_ms']:5.2f} m/s @ {site['dir_deg_from']:5.1f} deg"
                  f"   box mean {np.mean(speeds):5.2f} max {max(speeds):5.2f}")

    return rows


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def resolve_point(spec):
    """'site' | 'sts' | 'LAT,LON' -> (lat, lon) signed."""
    if spec in VERIFY_POINTS:
        return VERIFY_POINTS[spec]
    lat, lon = (float(x) for x in spec.split(","))
    return lat, lon


def main():
    ap = argparse.ArgumentParser(
        description="Roll Aurora forward from ERA5 and write a wind forecast CSV.")
    ap.add_argument("--date", default=INIT_DATE, help="init date YYYY-MM-DD")
    ap.add_argument("--init-hour", type=int, default=INIT_HOUR_UTC, choices=[0, 6, 12, 18],
                    help="init hour UTC; the history step is 6 h earlier")
    ap.add_argument("--steps", type=int, default=HORIZON_HOURS // 6,
                    help="number of 6 h steps (default covers the 7/14-7/15 window)")
    ap.add_argument("--verify-at", default="site",
                    help="which cell gets is_site_cell=1: 'site', 'sts', or 'LAT,LON'")
    ap.add_argument("--half", type=float, default=DEFAULT_HALF_DEG)
    ap.add_argument("--device", default="cpu",
                    help="cpu or cuda. MPS does not work: Aurora's Fourier "
                         "encoding needs float64, which Metal lacks.")
    ap.add_argument("--out", default="forecast.csv")
    args = ap.parse_args()

    from aurora import AuroraPretrained
    from era5 import build_core_batch, download_era5_core

    target_lat, target_lon = resolve_point(args.verify_at)
    date = datetime.strptime(args.date, "%Y-%m-%d")
    times = [f"{args.init_hour - 6:02d}:00", f"{args.init_hour:02d}:00"]

    print(f"init     : {args.date} {times[-1]}Z  (history {times[0]}Z)")
    print(f"box      : +/-{args.half} deg around {SITE_NAME}")
    print(f"verify at: {args.verify_at}  ({target_lat}, {target_lon})")

    static_p, surf_p, atmos_p = download_era5_core(date, times)
    batch = build_core_batch(static_p, surf_p, atmos_p)

    print("loading aurora-0.25-pretrained.ckpt ...")
    model = AuroraPretrained()
    model.load_checkpoint()

    rows = run_forecast(
        model, batch, steps=args.steps, device=args.device,
        half=args.half, label="aurora-0.25-pretrained",
        target_lat=target_lat, target_lon=target_lon,
        # Box stays on the deployment site even when verifying elsewhere, so one
        # rollout can be re-flagged for either point afterwards.
        center_lat=SITE_LAT, center_lon=SITE_LON)

    print(f"\nwrote {len(rows)} rows -> {write_forecast(rows, args.out)}")


if __name__ == "__main__":
    main()
