"""ERA5 -> Aurora 1.5 input Batch, from either of two sources.

Aurora 1.5 starts from TWO global states 6 h apart (t-6h and t). Each holds 18
surface fields plus 5 atmospheric fields on 13 pressure levels: about 360 MB per
state at float32, 720 MB per forecast. Over five years of twice-daily forecasts
that is far too much to keep, so the hindcast driver fetches a state, uses it
and lets it go.

Two sources, same output:

  arco  Google's public analysis-ready ERA5 Zarr store (ARCO-ERA5). No account
        and no queue; reads exactly the time steps needed. Needs outbound
        internet from wherever it runs. Final ERA5 lags ~3 months; the store
        also carries preliminary ERA5T to within a week or two of the present
        (checked 2026-12-19: final to 2026-09-30, ERA5T to 2026-12-12).
  cds   The Copernicus Climate Data Store, through era5.py's downloader. Needs
        ~/.cdsapirc. Requests queue, sometimes for a long time, so this is the
        fallback for dates ARCO does not have yet.

`fields_*` returns plain numpy arrays, and build_batch is the only place that
knows Aurora's Batch layout, so checks/check_05_hindcast.py can test the
assembly on a tiny synthetic grid without a model or a download.
"""
from __future__ import annotations

import pickle
from datetime import datetime, timedelta, timezone

import numpy as np

PRESSURE_LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]

# Aurora 1.5 surface INPUTS -> (ERA5 long name, short names a CDS NetCDF may use).
# The 7 output-only variables are padded by the model itself; insolation is
# computed here. This table is the v1 Test 3 mapping, checked against
# AuroraV1p5's own surf_vars on 2026-12-19.
SURF = {
    "2t": ("2m_temperature", ("t2m", "2t")),
    "10u": ("10m_u_component_of_wind", ("u10", "10u")),
    "10v": ("10m_v_component_of_wind", ("v10", "10v")),
    "msl": ("mean_sea_level_pressure", ("msl",)),
    "2d": ("2m_dewpoint_temperature", ("d2m", "2d")),
    "tcwv": ("total_column_water_vapour", ("tcwv",)),
    "tcc": ("total_cloud_cover", ("tcc",)),
    "100u": ("100m_u_component_of_wind", ("u100", "100u")),
    "100v": ("100m_v_component_of_wind", ("v100", "100v")),
    "sp": ("surface_pressure", ("sp",)),
    "lcc": ("low_cloud_cover", ("lcc",)),
    "mcc": ("medium_cloud_cover", ("mcc",)),
    "hcc": ("high_cloud_cover", ("hcc",)),
    "skt": ("skin_temperature", ("skt",)),
    "stl1": ("soil_temperature_level_1", ("stl1",)),
    "swvl1": ("volumetric_soil_water_layer_1", ("swvl1",)),
    "ci": ("sea_ice_cover", ("siconc", "ci")),
    # Aurora log-transforms snow depth internally; it takes RAW depth under this key.
    "scaled_sd": ("snow_depth", ("sd",)),
}
ATMOS = {
    "z": ("geopotential", ("z",)),
    "u": ("u_component_of_wind", ("u",)),
    "v": ("v_component_of_wind", ("v",)),
    "t": ("temperature", ("t",)),
    "q": ("specific_humidity", ("q",)),
}

ARCO_PATH = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
STATIC_REPO = "ikwessel/aurora-1.5"
STATIC_FILE = "aurora-0.25-v1.5-static.pickle"


def _naive_utc(t: datetime) -> datetime:
    return t.astimezone(timezone.utc).replace(tzinfo=None) if t.tzinfo else t


# ------------------------------------------------------------------ ARCO ---

class ArcoSource:
    """Reads single time steps from the ARCO-ERA5 Zarr store, anonymously."""
    name = "arco"

    def __init__(self, path=ARCO_PATH):
        import xarray as xr
        self.ds = xr.open_zarr(path, chunks=None, storage_options={"token": "anon"})
        missing = [v[0] for v in list(SURF.values()) + list(ATMOS.values()) if v[0] not in self.ds]
        if missing:
            raise KeyError(f"ARCO store lacks variables: {missing}")
        self.lat = self.ds["latitude"].values
        self.lon = self.ds["longitude"].values

    def time_range(self):
        """(first, last final-ERA5, last ERA5T) dates with data.

        The time axis itself runs past the data actually written, so read the
        store's attributes rather than the last coordinate value.
        """
        a = self.ds.attrs
        return a.get("valid_time_start"), a.get("valid_time_stop"), a.get("valid_time_stop_era5t")

    def fields(self, t: datetime):
        t = np.datetime64(_naive_utc(t))
        surf = {k: self.ds[name].sel(time=t).values.astype(np.float32) for k, (name, _) in SURF.items()}
        atmos = {k: self.ds[name].sel(time=t, level=PRESSURE_LEVELS).values.astype(np.float32)
                 for k, (name, _) in ATMOS.items()}
        if np.isnan(surf["2t"]).all():
            raise LookupError(f"ARCO has no data at {t} yet (all NaN); use --source cds")
        return surf, atmos


# ------------------------------------------------------------------- CDS ---

class CdsSource:
    """One CDS request per time step via era5.download_era5_core (cached on disk)."""
    name = "cds"

    def __init__(self, keep=False):
        self.keep = keep  # keep the downloaded NetCDFs (default: delete after reading)
        self.lat = self.lon = None

    def fields(self, t: datetime):
        import os
        import xarray as xr
        from era5 import download_era5_core, pick
        t = _naive_utc(t)
        extra = [long for k, (long, _) in SURF.items() if k not in ("2t", "10u", "10v", "msl")]
        static_p, surf_p, atmos_p = download_era5_core(t, [f"{t:%H}:00"], extra_surface=extra)
        with xr.open_dataset(surf_p, engine="netcdf4") as s, xr.open_dataset(atmos_p, engine="netcdf4") as a:
            surf = {k: s[pick(s, *shorts)].values[0].astype(np.float32) for k, (_, shorts) in SURF.items()}
            lev = pick(a, "pressure_level", "level")
            a = a.sel({lev: PRESSURE_LEVELS})
            atmos = {k: a[pick(a, *shorts)].values[0].astype(np.float32) for k, (_, shorts) in ATMOS.items()}
            self.lat = s[pick(s, "latitude")].values
            self.lon = s[pick(s, "longitude")].values
        if not self.keep:
            for p in (surf_p, atmos_p):
                os.remove(p)
        return surf, atmos


def make_source(name: str):
    return ArcoSource() if name == "arco" else CdsSource()


# ----------------------------------------------------------------- batch ---

def load_static(static_vars) -> dict:
    """Aurora 1.5's 36 static fields, from the official pickle on Hugging Face."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo_id=STATIC_REPO, filename=STATIC_FILE)
    with open(path, "rb") as f:
        static = pickle.load(f)
    missing = [k for k in static_vars if k not in static]
    if missing:
        raise KeyError(f"v1.5 static pickle is missing: {missing}")
    return {k: np.asarray(static[k], np.float32) for k in static_vars}


# ERA5 leaves some fields undefined (NaN) where they do not apply. AuroraV1p5
# has NO NaN handling: one NaN anywhere in the input spreads through attention
# to every grid point at the first step, and every forecast comes out NaN.
# Sea-ice cover is NaN over 99 % of land (34 % of the globe); over land there
# is no sea ice, so 0 is the physical value. (Found 2026-12-26: the first 2025
# hindcast was entirely NaN because of this.)
NAN_FILL = {"ci": 0.0}


def fill_nans(fields: dict) -> dict:
    """Fill the known-undefined fields; refuse any other NaN, by name."""
    out = {}
    for k, x in fields.items():
        if k in NAN_FILL:
            x = np.where(np.isnan(x), np.float32(NAN_FILL[k]), x).astype(np.float32, copy=False)
        out[k] = x
    bad = [k for k, x in out.items() if not np.isfinite(x).all()]
    if bad:
        raise ValueError(f"non-finite values in model input fields {bad}: "
                         "Aurora would turn the whole forecast into NaN")
    return out


def build_batch(prev, now, t_prev: datetime, t_now: datetime, lat, lon, static: dict):
    """Two (surf, atmos) states -> an Aurora Batch with history [t_prev, t_now].

    `prev` and `now` are what a source's fields() returns. Insolation is a
    computed input channel, worked out from the sun's position at each time.
    """
    import torch
    from aurora import Batch, Metadata
    from aurora.insolation import insolation

    (s0, a0), (s1, a1) = prev, now
    s0, s1, a0, a1 = fill_nans(s0), fill_nans(s1), fill_nans(a0), fill_nans(a1)
    static = fill_nans(static)
    pair = lambda x0, x1: torch.from_numpy(np.stack([x0, x1])[None].copy())

    surf = {k: pair(s0[k], s1[k]) for k in SURF}
    times = [_naive_utc(t_prev), _naive_utc(t_now)]
    sol = insolation(times, np.asarray(lat, np.float32), np.asarray(lon, np.float32), enforce_2d=True)
    surf["insolation"] = torch.from_numpy(np.asarray(sol, np.float32)[None].copy())

    return Batch(
        surf_vars=surf,
        static_vars={k: torch.from_numpy(v.copy()) for k, v in static.items()},
        atmos_vars={k: pair(a0[k], a1[k]) for k in ATMOS},
        metadata=Metadata(lat=torch.from_numpy(np.asarray(lat, np.float64).copy()),
                          lon=torch.from_numpy(np.asarray(lon, np.float64).copy()),
                          time=(times[1],),
                          atmos_levels=tuple(PRESSURE_LEVELS)),
    )


HISTORY = timedelta(hours=6)
