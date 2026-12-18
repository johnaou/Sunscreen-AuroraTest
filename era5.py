"""Module 3a -- ERA5 initial conditions: download from the CDS, build an Aurora Batch.

Split out from forecast.py because THIS is the part that changes per data source.
Test 1 pulls IFS-HRES analysis from NCAR RDA; Tests 2 and 3 pull ERA5 from the
Copernicus CDS; v1.5 wants a larger surface variable set. The rollout and the
extraction downstream of here are identical for all of them, so the seam belongs
exactly at the Batch.

SETUP
  A free Copernicus CDS account, key in ~/.cdsapirc
  (https://cds.climate.copernicus.eu/how-to-api), and the licences accepted for
  reanalysis-era5-single-levels and reanalysis-era5-pressure-levels.

DATA NOTE
  ERA5 is reanalysis with roughly 5 days of latency, so init dates must be in the
  past. That is exactly right for hindcasting the Healdsburg window, and exactly
  wrong for a live pre-deployment forecast -- that would need IFS-HRES T0.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import torch
import xarray as xr

from aurora import Batch, Metadata

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "era5_cache"

PRESSURE_LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]


def download_era5_core(date: datetime, times: list[str],
                       extra_surface: list[str] | None = None) -> tuple[Path, Path, Path]:
    """Download static + surface + pressure-level ERA5 for one day.

    `times` are the 6-hourly steps to fetch; the last two become Aurora's
    history and init steps. `extra_surface` is the extension point for v1.5's
    richer variable set. Every file is cached by name and re-used -- these are
    hundreds of megabytes and the CDS queue is slow.
    """
    # Imported here rather than at module scope: everything else in this file is
    # useful for inspecting already-downloaded data, and that should not require
    # credentials to be configured.
    import cdsapi

    DATA_DIR.mkdir(exist_ok=True)
    y, m, d = f"{date:%Y}", f"{date:%m}", f"{date:%d}"
    tag = "_".join(t.replace(":", "") for t in times)
    static_p = DATA_DIR / "static.nc"
    surf_p = DATA_DIR / f"surface_{y}{m}{d}_{tag}.nc"
    atmos_p = DATA_DIR / f"atmospheric_{y}{m}{d}_{tag}.nc"

    if static_p.exists() and surf_p.exists() and atmos_p.exists():
        return static_p, surf_p, atmos_p

    client = cdsapi.Client()

    # The static fields (surface geopotential, land-sea mask, soil type) do not
    # change, so any single date will do; 2023-01-01 is just a convention.
    if not static_p.exists():
        client.retrieve(
            "reanalysis-era5-single-levels",
            {"product_type": "reanalysis",
             "variable": ["geopotential", "land_sea_mask", "soil_type"],
             "year": "2023", "month": "01", "day": "01", "time": "00:00",
             "format": "netcdf"},
            str(static_p))

    if not surf_p.exists():
        client.retrieve(
            "reanalysis-era5-single-levels",
            {"product_type": "reanalysis",
             "variable": ["2m_temperature", "10m_u_component_of_wind",
                          "10m_v_component_of_wind", "mean_sea_level_pressure"]
                         + (extra_surface or []),
             "year": y, "month": m, "day": d, "time": times,
             "format": "netcdf"},
            str(surf_p))

    if not atmos_p.exists():
        client.retrieve(
            "reanalysis-era5-pressure-levels",
            {"product_type": "reanalysis",
             "variable": ["temperature", "u_component_of_wind", "v_component_of_wind",
                          "specific_humidity", "geopotential"],
             "pressure_level": [str(p) for p in PRESSURE_LEVELS],
             "year": y, "month": m, "day": d, "time": times,
             "format": "netcdf"},
            str(atmos_p))

    return static_p, surf_p, atmos_p


def pick(ds: xr.Dataset, *candidates: str) -> str:
    """First coordinate/variable name that is actually present.

    Scar tissue, not elegance: the CDS has renamed several of these across API
    versions (time -> valid_time, t2m vs 2t, level -> pressure_level), so a file
    downloaded last year and one downloaded today can differ.
    """
    for c in candidates:
        if c in ds.variables or c in ds.coords:
            return c
    raise KeyError(f"none of {candidates} in {list(ds.variables)}")


def build_core_batch(static_p: Path, surf_p: Path, atmos_p: Path) -> Batch:
    """Build a core-variable Aurora Batch (2t/10u/10v/msl + z/u/v/t/q + statics)."""
    static = xr.open_dataset(static_p, engine="netcdf4")
    surf = xr.open_dataset(surf_p, engine="netcdf4")
    atmos = xr.open_dataset(atmos_p, engine="netcdf4")

    time_dim = pick(surf, "valid_time", "time")
    level_dim = pick(atmos, "pressure_level", "level")

    # Aurora is initialised from TWO consecutive steps: it needs the tendency,
    # not just the state. i-1 is history, i is the analysis time the forecast
    # is issued from.
    i = surf.sizes[time_dim] - 1

    def spair(name): return torch.from_numpy(surf[name].values[[i - 1, i]][None].copy())
    def apair(name): return torch.from_numpy(atmos[name].values[[i - 1, i]][None].copy())
    def sfield(name): return torch.from_numpy(static[name].values[0].copy())

    valid = surf[time_dim].values.astype("datetime64[s]").astype(datetime)

    return Batch(
        surf_vars={"2t": spair(pick(surf, "t2m", "2t")),
                   "10u": spair(pick(surf, "u10", "10u")),
                   "10v": spair(pick(surf, "v10", "10v")),
                   "msl": spair(pick(surf, "msl"))},
        static_vars={"z": sfield(pick(static, "z")),
                     "slt": sfield(pick(static, "slt")),
                     "lsm": sfield(pick(static, "lsm"))},
        atmos_vars={"t": apair(pick(atmos, "t")), "u": apair(pick(atmos, "u")),
                    "v": apair(pick(atmos, "v")), "q": apair(pick(atmos, "q")),
                    "z": apair(pick(atmos, "z"))},
        metadata=Metadata(
            lat=torch.from_numpy(surf[pick(surf, "latitude")].values.copy()),
            lon=torch.from_numpy(surf[pick(surf, "longitude")].values.copy()),
            time=(valid[i],),
            atmos_levels=tuple(int(x) for x in atmos[level_dim].values)),
    )
