"""NWP-baseline checker -- run:  .venv/bin/python checks/check_08_nwp.py

Offline: builds small synthetic Zarr archives shaped like dynamical.org's GFS
(regular lat/lon, latitude descending, signed longitudes) and HRRR (Lambert
conformal x/y, GRID-RELATIVE winds), where the right answer is known.
  * axis_weights reproduces a linear field exactly, either axis direction
  * HRRR rotation: true north/east winds survive grid -> earth; speed preserved;
    the angle matches the closed-form Lambert value cone * (lon - lon0)
  * GFS archive: linear u/v fields come out exact at the stations
  * HRRR archive: a uniform EARTH wind stored grid-relative comes back earth-relative
  * leads 1-36 picked by value; a missing lead is an error; NaN leads are skipped;
    an all-NaN init is an error; absent inits are detected
"""
import sys, os, tempfile
from datetime import datetime, timedelta, timezone
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import xarray as xr

import nwp_baseline as nb
from points import axis_weights

passed = failed = 0

def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1; print(f"  ok   {name}")
    else:
        failed += 1; print(f"  FAIL {name}" + (f"\n         {detail}" if detail else ""))

UTC = timezone.utc
HRRR_WKT = ('PROJCS["unnamed",GEOGCS["GRIB",DATUM["unnamed",SPHEROID["Sphere",6371229,0]],'
            'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
            'PROJECTION["Lambert_Conformal_Conic_2SP"],PARAMETER["latitude_of_origin",38.5],'
            'PARAMETER["central_meridian",-97.5],PARAMETER["standard_parallel_1",38.5],'
            'PARAMETER["standard_parallel_2",38.5],PARAMETER["false_easting",0],'
            'PARAMETER["false_northing",0],UNIT["Metre",1]]')
STATIONS = [{"station": "STS", "lat": 38.51, "lon": -122.81},
            {"station": "AAT", "lat": 41.49, "lon": -120.56},
            {"station": "FAT", "lat": 36.78, "lon": -119.72}]
INITS = [datetime(2025, 7, 1, 0, tzinfo=UTC), datetime(2025, 7, 1, 12, tzinfo=UTC)]
LEAD_H = np.arange(0, 49)


# ----------------------------------------------------------- axis_weights ---
print("\naxis_weights -- regular non-periodic grids")
ya, xa = np.linspace(42.5, 36.0, 27), np.linspace(-125.0, -119.0, 25)  # lat DEScending
field = 2.0 * ya[:, None] - 3.0 * xa[None, :] + 1.0
py, px = np.array([38.51, 41.49, 36.78]), np.array([-122.81, -120.56, -119.72])
w = axis_weights(ya, xa, py, px)
check("linear field exact (descending y)", np.allclose(w.apply(field), 2 * py - 3 * px + 1))
w2 = axis_weights(ya[::-1], xa, py, px)
check("linear field exact (ascending y)", np.allclose(w2.apply(field[::-1]), 2 * py - 3 * px + 1))
try:
    axis_weights(ya, xa, [50.0], [-120.0]); check("outside the grid raises", False)
except ValueError:
    check("outside the grid raises", True)


# ----------------------------------------------------------- HRRR rotation ---
print("\nHRRR rotation -- grid-relative -> earth-relative")
from pyproj import CRS, Transformer
crs = CRS.from_wkt(HRRR_WKT)
tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
lat, lon = py, px
ex, ey = nb.grid_east_vectors(crs, lat, lon)
x0, y0 = tr.transform(lon, lat)
x1, y1 = tr.transform(lon, lat + 0.01)
gn = np.array([x1 - x0, y1 - y0]); gn /= np.hypot(*gn)
u, v = nb.grid_to_earth(gn[0], gn[1], ex, ey)
check("true-north wind -> (0, 1)", np.allclose(u, 0, atol=1e-3) and np.allclose(v, 1, atol=1e-3), f"{u} {v}")
u, v = nb.grid_to_earth(ex, ey, ex, ey)
check("true-east wind -> (1, 0)", np.allclose(u, 1) and np.allclose(v, 0, atol=1e-9))
ug, vg = np.array([3.0, -2.0, 0.5]), np.array([4.0, 7.0, -6.0])
u, v = nb.grid_to_earth(ug, vg, ex, ey)
check("rotation preserves speed", np.allclose(np.hypot(u, v), np.hypot(ug, vg)))
cone = np.sin(np.radians(38.5))
angle = np.degrees(np.arctan2(ey, ex))
check("angle = cone * (lon - lon0)", np.allclose(angle, cone * (lon + 97.5), atol=0.05),
      f"{angle} vs {cone * (lon + 97.5)}")
check("NorCal rotation is ~14-16 deg (not negligible)", np.all((np.abs(angle) > 13) & (np.abs(angle) < 17)))


# ------------------------------------------------------ synthetic archives ---
def gfs_archive(path, nan_leads=(), drop_lead=None):
    lat = np.arange(43.0, 35.75, -0.25); lon = np.arange(-126.0, -117.75, 0.25)
    leads = [h for h in LEAD_H if h != drop_lead]
    shape = (len(INITS), len(leads), len(lat), len(lon))
    L = np.array(leads, float)[None, :, None, None]
    u = (0.5 * lat[None, None, :, None] + 0.1 * lon[None, None, None, :] + 0.01 * L) * np.ones(shape)
    v = (-0.2 * lat[None, None, :, None] + 0.3 * lon[None, None, None, :] - 0.02 * L) * np.ones(shape)
    for h in nan_leads:
        u[:, leads.index(h)] = np.nan; v[:, leads.index(h)] = np.nan
    ds = xr.Dataset({"wind_u_10m": (("init_time", "lead_time", "latitude", "longitude"), u.astype("f4")),
                     "wind_v_10m": (("init_time", "lead_time", "latitude", "longitude"), v.astype("f4"))},
                    coords={"init_time": np.array([t.replace(tzinfo=None) for t in INITS], "datetime64[ns]"),
                            "lead_time": np.array(leads, "timedelta64[h]").astype("timedelta64[ns]"),
                            "latitude": lat, "longitude": lon})
    ds.to_zarr(path, mode="w")
    return path


def hrrr_archive(path, ue=3.0, vn=4.0):
    """A uniform EARTH wind (ue, vn) everywhere, stored grid-relative like HRRR."""
    xs = np.arange(-2.4e6, -1.7e6, 3000.0); ys = np.arange(7.0e5, -1.0e5, -3000.0)  # y descending
    X, Y = np.meshgrid(xs, ys)
    glon, glat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(X, Y)
    gex, gey = nb.grid_east_vectors(crs, glat.ravel(), glon.ravel())
    gex, gey = gex.reshape(X.shape), gey.reshape(X.shape)
    # inverse of grid_to_earth: grid = ue * east_g + vn * north_g, north_g = (-ey, ex)
    ug = ue * gex - vn * gey
    vg = ue * gey + vn * gex
    shape = (len(INITS), len(LEAD_H)) + X.shape
    ds = xr.Dataset({"wind_u_10m": (("init_time", "lead_time", "y", "x"), (ug * np.ones(shape)).astype("f4")),
                     "wind_v_10m": (("init_time", "lead_time", "y", "x"), (vg * np.ones(shape)).astype("f4")),
                     "spatial_ref": ((), 0, {"crs_wkt": HRRR_WKT})},
                    coords={"init_time": np.array([t.replace(tzinfo=None) for t in INITS], "datetime64[ns]"),
                            "lead_time": np.array(LEAD_H, "timedelta64[h]").astype("timedelta64[ns]"),
                            "y": ys, "x": xs})
    ds.to_zarr(path, mode="w")
    return path


tmp = tempfile.mkdtemp()

print("\nGFS-shaped archive -- exact interpolation, leads, NaN handling")
a = nb.Archive("gfs", STATIONS, url=gfs_archive(os.path.join(tmp, "gfs.zarr"), nan_leads=(20,)))
check("leads 1..36 selected by value", a.lead_idx == list(range(1, 37)))
u, v = a.station_uv(INITS[1])
L = np.arange(1, 37, dtype=float)[:, None]
exp_u = 0.5 * py[None] + 0.1 * px[None] + 0.01 * L
exp_v = -0.2 * py[None] + 0.3 * px[None] - 0.02 * L
fin = np.isfinite(u[:, 0])
check("u, v exact at stations", np.allclose(u[fin], exp_u[fin], atol=1e-4) and np.allclose(v[fin], exp_v[fin], atol=1e-4))
check("no rotation for GFS", a.rotate is None)
check("cut-out is small (not the whole grid)", a.isel["latitude"].stop - a.isel["latitude"].start < 29)
rows = nb.init_rows(a, INITS[0], STATIONS)
check("NaN lead skipped: 35 leads x 3 stations", len(rows) == 35 * 3 and not any(r["lead_hours"] == 20 for r in rows))
check("rows labelled gfs with valid = init + lead",
      all(r["model"] == "gfs" for r in rows) and rows[0]["valid_time_utc"] == "2025-07-01T01:00:00+00:00")
check("has_init true / false", a.has_init(INITS[0]) and not a.has_init(datetime(2025, 7, 2, tzinfo=UTC)))

all_nan = nb.Archive("gfs", STATIONS, url=gfs_archive(os.path.join(tmp, "gfs_nan.zarr"), nan_leads=range(0, 49)))
try:
    nb.init_rows(all_nan, INITS[0], STATIONS); check("all-NaN init raises", False)
except ValueError:
    check("all-NaN init raises", True)
try:
    nb.Archive("gfs", STATIONS, url=gfs_archive(os.path.join(tmp, "gfs_gap.zarr"), drop_lead=30))
    check("missing lead raises", False)
except ValueError as e:
    check("missing lead raises", "30" in str(e), str(e))

print("\nHRRR-shaped archive -- grid-relative storage, earth-relative output")
h = nb.Archive("hrrr", STATIONS, url=hrrr_archive(os.path.join(tmp, "hrrr.zarr")))
u, v = h.station_uv(INITS[0])
check("uniform earth wind (3, 4) recovered", np.allclose(u, 3.0, atol=0.01) and np.allclose(v, 4.0, atol=0.01),
      f"u {u[0]} v {v[0]}")
rows = nb.init_rows(h, INITS[0], STATIONS)
d = np.array([r["dir_deg_from"] for r in rows])
# wind toward (3, 4) blows FROM the south-west: 180 + atan2(3, 4) = 216.87 deg
check("direction from = 216.9 deg at every station", np.allclose(d, 216.9, atol=0.2), f"{set(d)}")
check("speed = 5 m/s", np.allclose([r["speed_ms"] for r in rows], 5.0, atol=0.01))
ug, vg = h.ds.wind_u_10m.values[0, 0], h.ds.wind_v_10m.values[0, 0]
raw_dir = (np.degrees(np.arctan2(-ug, -vg)) % 360).mean()
check("without rotation the direction would be off by >10 deg", abs(raw_dir - 216.87) > 10, f"{raw_dir}")

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
