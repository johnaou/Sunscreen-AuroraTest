"""Earth2Studio hindcast checker -- run:  .venv/bin/python checks/check_11_e2s.py

No GPU, no download, no earth2studio: the model-independent parts on
synthetic data, and the forecast loop with a fake model and a fake fetch_data.
  * parse_var: Earth2Studio names -> ERA5 single-level / pressure-level
  * relative_humidity: a hand-worked value, saturation over water and over ice
  * era5_fields: order, level selection, derived r, tp06 as a 6-hour sum, NaN checks
  * CachedSource: the data-source protocol fetch_data calls
  * output_rows / forecast_rows: both iterator APIs, lead window, interpolation
  * main with a fake model: background fetch, a failed init, files bench can read
"""
import sys, os, tempfile, types
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import xarray as xr

import e2s_hindcast as E

passed = failed = 0

def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1; print(f"  ok   {name}")
    else:
        failed += 1; print(f"  FAIL {name}" + (f"\n         {detail}" if detail else ""))

def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False

UTC = timezone.utc
H = np.timedelta64(1, "h")
STATIONS = [{"station": "STS", "lat": 38.51, "lon": -122.81},
            {"station": "AAT", "lat": 41.49, "lon": -120.56},
            {"station": "FAT", "lat": 36.78, "lon": -119.72}]
LAT = np.linspace(90, -90, 721); LON = np.arange(1440) * 0.25


# --------------------------------------------------------------- parse_var ---
print("\nparse_var -- names")
check("u10m, tp06 single-level", E.parse_var("u10m") == (None, None) and E.parse_var("tp06") == (None, None))
check("u850 -> (u, 850); r50 -> (r, 50)", E.parse_var("u850") == ("u", 850) and E.parse_var("r50") == ("r", 50))
check("unknown variable refused", raises(lambda: E.parse_var("sst"), KeyError))
check("level not read here refused", raises(lambda: E.parse_var("t975"), KeyError))
check("every input of the three models has a source",
      all(E.parse_var(v) is not None for v in
          ["u10m", "v10m", "u100m", "v100m", "t2m", "sp", "msl", "tcwv", "tp06"]
          + [f"{p}{l}" for p in "uvztqr" for l in E.PRESSURE_LEVELS]))


# ------------------------------------------------------- relative_humidity ---
print("\nrelative_humidity -- ERA5's mixed-phase definition")
# 20 °C, 1000 hPa, q = 7.3 g/kg: e = 1168.5 Pa, e_sat(water) = 2337 Pa -> 50.0 %
r = E.relative_humidity(0.0073, 293.15, 1e5)
check("hand-worked value 20 °C, 7.3 g/kg, 1000 hPa -> 50.0 %", abs(float(r) - 50.0) < 0.1, f"{float(r)}")

def q_sat(es, p, eps=0.621981):  # invert e = p q / (eps + (1-eps) q)
    return eps * es / (p - (1 - eps) * es)
es_w = 611.21 * np.exp(17.502 * (290 - 273.16) / (290 - 32.19))
es_i = 611.21 * np.exp(22.587 * (240 - 273.16) / (240 + 0.7))
check("saturated over water at 17 °C -> 100 %", abs(float(E.relative_humidity(q_sat(es_w, 85000), 290, 85000)) - 100) < 1e-3)
check("saturated over ice at -33 °C -> 100 %", abs(float(E.relative_humidity(q_sat(es_i, 30000), 240, 30000)) - 100) < 1e-3)
check("vectorised, float32 out", E.relative_humidity(np.full((2, 3), 0.005), np.full((2, 3), 280.0), 70000).dtype == np.float32)


# ------------------------------------------------------------- era5_fields ---
print("\nera5_fields -- synthetic ARCO store")
init = datetime(2025, 7, 1, 12, tzinfo=UTC)
times = np.array([np.datetime64("2025-07-01T00") + i * H for i in range(13)], dtype="datetime64[ns]")  # 00Z..12Z hourly
levels = np.array([1, 10] + E.PRESSURE_LEVELS + [975])  # ARCO has more levels than any model uses
nt, nl = len(times), len(levels)
data = {}
for k, v in E.SFC.items():
    base = float(list(E.SFC).index(k) + 1)
    data[v] = (("time", "latitude", "longitude"), np.broadcast_to(np.float32(base), (nt, 721, 1440)))
# hourly precipitation = hour of day (mm -> m), so tp06 at 12Z = (7+...+12)/1000
tp = np.broadcast_to(np.arange(nt, dtype=np.float32)[:, None, None] / 1000, (nt, 721, 1440))
data[E.TP] = (("time", "latitude", "longitude"), tp)
for p, v in E.PL.items():  # value = level, so level selection can be checked
    data[v] = (("time", "level", "latitude", "longitude"),
               np.broadcast_to(levels[None, :, None, None].astype(np.float32), (nt, nl, 721, 1440)))
ds = xr.Dataset(data, coords={"time": times, "level": levels, "latitude": LAT, "longitude": LON})
# realistic q, t at 850 hPa for the derived-r check
q850 = np.full((nt, nl, 721, 1440), 0.0073, np.float32)
t850 = np.full((nt, nl, 721, 1440), 293.15, np.float32)
ds_r = ds.assign({E.PL["q"]: (("time", "level", "latitude", "longitude"), q850),
                  E.PL["t"]: (("time", "level", "latitude", "longitude"), t850)})

vars_ = ["u850", "msl", "t2m", "z50", "tp06", "u10m", "w500"]
f = E.era5_fields(ds, init, vars_)
check("shape (V, 721, 1440), float32", f.shape == (len(vars_), 721, 1440) and f.dtype == np.float32)
check("order follows the variable list", f[1, 0, 0] == list(E.SFC).index("msl") + 1 and f[2, 0, 0] == list(E.SFC).index("t2m") + 1)
check("pressure field selected by level (u850 = 850, z50 = 50, w500 = 500)",
      f[0].max() == 850 and f[3].max() == 50 and f[6].max() == 500)
check("tp06 = sum of the 6 hourly totals ending at init (07..12Z)", np.allclose(f[4], sum(range(7, 13)) / 1000))
fr = E.era5_fields(ds_r, init, ["r850", "q850"])
# same q and t as the hand-worked case, at 850 instead of 1000 hPa: e scales with p -> 42.5 %
check("r derived from q and t, at its own level's pressure (-> 42.5 %)", abs(fr[0].mean() - 42.5) < 0.1, f"{fr[0].mean()}")
nan_ds = ds.assign({E.SFC["sp"]: (("time", "latitude", "longitude"),
                                  np.where(np.arange(721)[None, :, None] == 5, np.nan, 1.0).astype(np.float32) * np.ones((nt, 1, 1440), np.float32))})
check("a field with NaNs refused, naming it", raises(lambda: E.era5_fields(nan_ds, init, ["sp", "msl"]), ValueError))
all_nan = ds.assign({v: (ds[v].dims, np.full(ds[v].shape, np.nan, np.float32)) for v in [E.SFC["t2m"], E.SFC["msl"]]})
check("all-NaN time -> LookupError (not in ARCO yet)", raises(lambda: E.era5_fields(all_nan, init, ["t2m", "msl"]), LookupError))
check("wrong grid refused", raises(lambda: E.era5_fields(ds.isel(longitude=slice(0, 720)), init, ["msl"]), ValueError))


# -------------------------------------------------- input_times / source ---
print("\ninput_times / CachedSource")
fuxi_leads = np.array([-6, 0], dtype="timedelta64[h]").astype("timedelta64[ns]")
it = E.input_times(init, fuxi_leads)
check("FuXi reads init-6h and init", it == [init - timedelta(hours=6), init])
check("SFNO reads init only", E.input_times(init, np.array([0], dtype="timedelta64[ns]")) == [init])
stk = {E._t64(t): np.stack([np.full((721, 1440), i * 10 + j, np.float32) for j in range(3)]) for i, t in enumerate(it)}
src = E.CachedSource(["a", "b", "c"], stk)
da = src(np.array([E._t64(it[1])]), ["c", "a"])
check("DataArray [time, variable, lat, lon]", da.dims == ("time", "variable", "lat", "lon") and da.shape == (1, 2, 721, 1440))
check("variables picked by name, in the order asked", da.values[0, 0, 0, 0] == 12 and da.values[0, 1, 0, 0] == 10)
check("lat 90 -> -90, lon 0 -> 359.75", da.lat.values[0] == 90 and da.lat.values[-1] == -90 and da.lon.values[-1] == 359.75)
check("time not prepared refused", raises(lambda: src(np.array([E._t64(init + timedelta(hours=6))]), ["a"]), KeyError))


# ------------------------------------------------------------- output_rows ---
print("\noutput_rows -- both iterator APIs")
# linear field in lat/lon -> bilinear interpolation is exact
lon_signed = (LON + 180) % 360 - 180
lin = (2.0 * LAT[:, None] - 0.5 * lon_signed[None, :] + 3.0).astype(np.float32)
U = np.broadcast_to(np.float32(3.0), (721, 1440)); V = np.broadcast_to(np.float32(4.0), (721, 1440))

def as_dataarray(lead_h, u=U, v=V):
    d = np.stack([np.zeros((721, 1440), np.float32), u, v])[None, None]
    return xr.DataArray(d, dims=["time", "lead_time", "variable", "lat", "lon"],
                        coords={"time": [E._t64(init)], "lead_time": [np.timedelta64(lead_h, "h")],
                                "variable": ["msl", "u10m", "v10m"], "lat": LAT, "lon": LON})

def as_tuple(lead_h, u=U, v=V):
    d = np.stack([u, np.zeros((721, 1440), np.float32), v])[None, None]
    return d, OrderedDict(time=np.array([E._t64(init)]), lead_time=np.array([np.timedelta64(lead_h, "h")]),
                          variable=np.array(["u10m", "t2m", "v10m"]), lat=LAT, lon=LON)

for name, make in [("DataArray (1.0)", as_dataarray), ("(tensor, coords) (<1.0)", as_tuple)]:
    rows, lead = E.output_rows(make(24), init, STATIONS, "sfno", {})
    check(f"{name}: 3 rows at 24 h, u=3 v=4 -> 5 m/s from 216.9°",
          lead == 24 and len(rows) == 3 and all(abs(r["speed_ms"] - 5) < 1e-6 and abs(r["dir_deg_from"] - 216.9) < 0.1 for r in rows))
    check(f"{name}: lead 6 h outside the window -> no rows", E.output_rows(make(6), init, STATIONS, "sfno", {})[0] == [])
rows, _ = E.output_rows(as_dataarray(12, u=lin, v=np.zeros_like(lin)), init, STATIONS, "sfno", {})
want = np.array([2 * s["lat"] - 0.5 * s["lon"] + 3 for s in STATIONS])
check("bilinear: linear field exact at the stations", np.allclose([r["speed_ms"] for r in rows], np.abs(want), atol=2e-3),
      f"{[r['speed_ms'] for r in rows]} vs {want}")
r0 = rows[0]
check("row fields: model, init, valid = init + lead", r0["model"] == "sfno" and r0["init_time_utc"] == init.isoformat()
      and r0["valid_time_utc"] == (init + timedelta(hours=12)).isoformat())
nan_u = U.copy(); nan_u = np.array(nan_u); nan_u[:] = np.nan
check("non-finite wind at the stations refused", raises(lambda: E.output_rows(as_dataarray(18, u=nan_u), init, STATIONS, "x", {}), ValueError))

class FakeTorch:  # stands in for a CUDA tensor
    def __init__(self, a): self.a = a
    def detach(self): return self
    def float(self): return self
    def cpu(self): return self
    def numpy(self): return self.a
check("to_numpy: torch-like and CuPy-like arrays", np.allclose(E.to_numpy(FakeTorch(np.ones(3))), 1)
      and np.allclose(E.to_numpy(types.SimpleNamespace(get=lambda: np.full(2, 7.0))), 7))


# ---------------------------------------------------- forecast_rows, fakes ---
print("\nforecast_rows -- fake model and fetch_data")
fake_e2s = types.ModuleType("earth2studio"); fake_data = types.ModuleType("earth2studio.data")
fetched = {}
def fake_fetch_data(source, time, variable, lead_time, device="cpu"):
    t = [np.datetime64(time[0] + L, "ns") for L in lead_time]
    fetched["times"] = t
    return source(np.array(t), list(variable))
fake_data.fetch_data = fake_fetch_data
sys.modules["earth2studio"] = fake_e2s; sys.modules["earth2studio.data"] = fake_data

class FakeModel:
    def __init__(self, leads_in, first_is_ic):
        self.leads_in, self.first_is_ic, self.closed, self.steps = leads_in, first_is_ic, False, 0
    def input_coords(self):
        return OrderedDict(variable=np.array(["u10m", "v10m", "msl"]), lead_time=self.leads_in)
    def create_iterator(self, x):
        start = 0 if self.first_is_ic else 6
        def gen():
            try:
                for L in range(start, 61, 6):
                    self.steps += 1
                    yield as_dataarray(L)
            finally:
                self.closed = True
        return gen()

stk3 = {E._t64(t): np.zeros((3, 721, 1440), np.float32) for t in it}
for first_is_ic in (True, False):
    m = FakeModel(fuxi_leads, first_is_ic)
    rows, _ = E.forecast_rows(m, E.CachedSource(["u10m", "v10m", "msl"], stk3), init, STATIONS, "cpu", "fuxi")
    leads = sorted({r["lead_hours"] for r in rows})
    tag = "first yield = initial state" if first_is_ic else "first yield = +6 h"
    check(f"{tag}: leads 12..36 only, 3 x 5 rows", leads == [12, 18, 24, 30, 36] and len(rows) == 15, f"{leads}")
    check(f"{tag}: stops at 36 h and closes the iterator", m.closed and m.steps == (7 if first_is_ic else 6), f"{m.steps}")
check("fetch_data asked for init-6h and init", fetched["times"] == [E._t64(init - timedelta(hours=6)), E._t64(init)])


# --------------------------------------------------- main loop, fake model ---
print("\nmain -- fake model and ERA5")
def fake_fields(ds_, t_, variables):
    if t_.day == 31 and t_.hour == 12:
        raise LookupError("missing ERA5 hour")
    return np.zeros((len(variables), 721, 1440), np.float32)
E.era5_fields = fake_fields
E.load_model = lambda model, device: FakeModel(np.array([0], dtype="timedelta64[ns]"), False)
xr_open = xr.open_zarr
xr.open_zarr = lambda *a, **k: None
out = tempfile.mkdtemp()
sys.argv = ["e2s_hindcast.py", "--model", "pangu6", "--split", "val", "--limit", "4", "--device", "cpu",
            "--out-dir", out, "--fetch-workers", "2"]
code = 0
try:
    E.main()
except SystemExit as e:
    code = e.code
finally:
    xr.open_zarr = xr_open
files = [f for d in ("2024", "2025") if os.path.isdir(os.path.join(out, "pangu6", d))
         for f in os.listdir(os.path.join(out, "pangu6", d))]
check("3 inits written under the model's label, the failed one skipped", len(files) == 3, f"{files}")
check("exit code 1 when an init failed", code == 1)
import bench
p = next(os.path.join(out, "pangu6", d, f) for d in ("2024", "2025")
         if os.path.isdir(os.path.join(out, "pangu6", d)) for f in sorted(os.listdir(os.path.join(out, "pangu6", d))))
r = bench.read_points(p)
check("files readable by bench, 66 stations x 5 leads", len(r) == 66 * 5, f"{len(r)}")

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
