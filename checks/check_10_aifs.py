"""AIFS hindcast checker -- run:  .venv/bin/python checks/check_10_aifs.py

No GPU, no download, no anemoi: the model-independent parts, on synthetic data.
  * triangle_weights: exact for linear fields on a scattered grid; 0/360 longitudes
  * era5_state: every AIFS input present, pressure-level naming, shape checked
  * input_state: two times stacked (t-6h first) after regridding
  * state_rows: lead window 12-36 h, rows from N320-like flat fields
  * the main loop with a fake runner: background fetch, a failed init
"""
import sys, os, tempfile
from datetime import datetime, timedelta, timezone
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import xarray as xr

import aifs_hindcast as A
from points import triangle_weights

passed = failed = 0

def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1; print(f"  ok   {name}")
    else:
        failed += 1; print(f"  FAIL {name}" + (f"\n         {detail}" if detail else ""))

UTC = timezone.utc
rng = np.random.default_rng(0)
STATIONS = [{"station": "STS", "lat": 38.51, "lon": -122.81},
            {"station": "AAT", "lat": 41.49, "lon": -120.56},
            {"station": "FAT", "lat": 36.78, "lon": -119.72}]
plat = np.array([s["lat"] for s in STATIONS]); plon = np.array([s["lon"] for s in STATIONS])

# a scattered "reduced Gaussian-like" global grid, longitudes 0..360 like AIFS output
glat = rng.uniform(-90, 90, 200_000); glon = rng.uniform(0, 360, 200_000)
glon_signed = (glon + 180) % 360 - 180


# ------------------------------------------------------- triangle_weights ---
print("\ntriangle_weights -- scattered grid -> stations")
w = triangle_weights(glat, glon, plat, plon)
f = 2.0 * glat - 0.5 * glon_signed + 3.0
check("linear field exact", np.allclose(w.apply(f), 2 * plat - 0.5 * plon + 3), f"{w.apply(f)}")
check("weights sum to 1 and are non-negative", np.allclose(w.w.sum(1), 1) and (w.w >= -1e-12).all())
w2 = triangle_weights(glat, glon_signed, plat, plon + 360)
check("same weights whatever the longitude convention", np.allclose(w2.apply(f), w.apply(f)))
check("only nearby grid points used", np.all(np.abs(glat[w.idx] - plat[:, None]) < 3))


# -------------------------------------------------------------- era5_state ---
print("\nera5_state / input_state -- names, levels, stacking")
lat = np.linspace(90, -90, 721); lon = np.arange(0, 360, 0.25)
times = np.array([np.datetime64("2025-07-01T06"), np.datetime64("2025-07-01T12")])
levels = np.array([1, 10] + A.LEVELS + [975])  # ARCO has more levels than AIFS uses
small = {}
for k, v in A.SFC.items():
    small[v] = (("time", "latitude", "longitude"), np.zeros((2, 721, 1440), np.float32) + (1 if v == "2m_temperature" else 0))
for k, v in A.PL.items():
    # value = level, so the right level can be checked after selection
    small[v] = (("time", "level", "latitude", "longitude"),
                np.broadcast_to(levels[None, :, None, None].astype(np.float32), (2, len(levels), 721, 1440)))
ds = xr.Dataset(small, coords={"time": times, "level": levels, "latitude": lat, "longitude": lon})
t = datetime(2025, 7, 1, 12, tzinfo=UTC)
st = A.era5_state(ds, t)
want = set(A.SFC) | {f"{p}_{l}" for p in A.PL for l in A.LEVELS}
check("all 16 surface + 6x13 level inputs, nothing else", set(st) == want, f"{sorted(set(st) ^ want)[:5]}")
check("pressure field named and selected by level (u_850 = 850)", st["u_850"].max() == 850 and st["w_50"].max() == 50)
check("w (vertical velocity) is an input", "w_500" in st)
calls = []
def fake_regrid(x):
    calls.append(1); return x[::40, ::40].ravel()  # stand-in for N320
s_in = A.input_state(ds, t, regrid=fake_regrid)
check("each field stacked as (2, n_points)", all(v.shape == (2, 19 * 36) for v in s_in["fields"].values()))
check("date is naive UTC init", s_in["date"] == datetime(2025, 7, 1, 12))
ds_t = ds.copy(); ds_t["2m_temperature"] = ds["2m_temperature"].copy(data=np.stack([np.zeros((721, 1440)), np.ones((721, 1440))]).astype(np.float32))
check("t-6h first, then init", np.all(A.input_state(ds_t, t, fake_regrid)["fields"]["2t"][:, 0] == [0, 1]))
bad = ds.isel(longitude=slice(0, 720))
try:
    A.era5_state(bad, t); check("wrong grid shape refused", False)
except ValueError:
    check("wrong grid shape refused", True)


# -------------------------------------------------------------- state_rows ---
print("\nstate_rows -- lead window and values")
init = datetime(2025, 7, 1, 0, tzinfo=UTC)
def out_state(lead):
    return {"date": datetime(2025, 7, 1) + timedelta(hours=lead), "latitudes": glat, "longitudes": glon,
            "fields": {"10u": np.full(glat.shape, 3.0), "10v": np.full(glat.shape, 4.0)}}
rows = [r for L in range(0, 42, 6) for r in A.state_rows(out_state(L), init, STATIONS, w)]
leads = sorted({r["lead_hours"] for r in rows})
check("leads 12, 18, 24, 30, 36 only", leads == [12.0, 18.0, 24.0, 30.0, 36.0], f"{leads}")
check("3 stations x 5 leads", len(rows) == 15)
check("u=3, v=4 -> 5 m/s from 216.9 deg",
      all(abs(r["speed_ms"] - 5) < 1e-6 and abs(r["dir_deg_from"] - 216.9) < 0.1 for r in rows))
check("labelled aifs11", rows[0]["model"] == "aifs11")


# --------------------------------------------------- main loop, fake runner ---
print("\nmain -- fake runner and ERA5")
class FakeRunner:
    def run(self, input_state, lead_time):
        for L in range(6, lead_time + 1, 6):
            s = out_state(0); s["date"] = input_state["date"] + timedelta(hours=L); yield s
seen = []
def fake_input(ds_, t_, regrid=None):
    seen.append(t_)
    if t_.day == 31 and t_.hour == 12:
        raise LookupError("missing ERA5 hour")
    return {"date": t_.replace(tzinfo=None), "fields": {}}
A.input_state, A.load_runner = fake_input, lambda device: FakeRunner()
xr_open = xr.open_zarr
xr.open_zarr = lambda *a, **k: None
out = tempfile.mkdtemp()
sys.argv = ["aifs_hindcast.py", "--split", "val", "--limit", "4", "--device", "cpu", "--out-dir", out]
code = 0
try:
    A.main()
except SystemExit as e:
    code = e.code
finally:
    xr.open_zarr = xr_open
written = sorted(os.listdir(os.path.join(out, "aifs11", "2024"))) + sorted(os.listdir(os.path.join(out, "aifs11", "2025")))
check("3 inits written, the failed one skipped", len(written) == 3, f"{written}")
check("exit code 1 when an init failed", code == 1)
import bench
r = bench.read_points(os.path.join(out, "aifs11", "2024", written[0]))
check("files readable by bench, 66 stations x 5 leads", len(r) == 66 * 5, f"{len(r)}")

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
