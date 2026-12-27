"""Hindcast pipeline checker -- run:  .venv/bin/python checks/check_05_hindcast.py

Everything in the Aurora 1.5 hindcast pipeline except the model and the
download, which are tested for real by the FarmShare smoke job:
  * bilinear interpolation: exact on linear fields, descending latitude, the 0/360 seam
  * the init schedule covers the split's valid period and nothing else
  * rows come out in bench.py's format and round-trip through it
  * build_batch lays out an Aurora 1.5 Batch correctly
  * run_init's glue (weights from the CROPPED prediction grid, 36 h cut-off),
    with a fake rollout and a fake ERA5 source
"""
import sys, os, tempfile
from datetime import datetime, timedelta, timezone
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

import bench, hindcast, points

passed = failed = 0

def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1; print(f"  ok   {name}")
    else:
        failed += 1; print(f"  FAIL {name}" + (f"\n         {detail}" if detail else ""))

UTC = timezone.utc
LAT = np.arange(90, -90.01, -0.25)        # ERA5: 721 rows, DEScending
LON = np.arange(0, 360, 0.25)              # 1440 columns, 0..359.75


# ---------------------------------------------------------------- bilinear --
print("\nbilinear_weights -- exact on linear fields")
rng = np.random.default_rng(0)
plat = rng.uniform(36.5, 42.0, 50)
plon = rng.uniform(-124.5, -119.5, 50)
w = points.bilinear_weights(LAT, LON, plat, plon)
field = 2.0 * LAT[:, None] + 0.5 * LON[None, :]          # linear in lat and lon
got = w.apply(field)
want = 2.0 * plat + 0.5 * (plon % 360)
check("linear field reproduced at 50 NorCal points", np.allclose(got, want, atol=1e-9),
      f"max err {np.abs(got - want).max()}")
w1 = points.bilinear_weights(LAT, LON, [38.5], [-122.75])
check("a point on a grid node returns that node's value",
      np.isclose(w1.apply(field)[0], field[np.argmin(abs(LAT - 38.5)), np.argmin(abs(LON - 237.25))]))
ws = points.bilinear_weights(LAT, LON, [0.0], [-0.125])  # halfway between 359.75 and 0
seam = np.zeros((len(LAT), len(LON))); seam[:, -1] = 10.0
check("interpolates across the 0/360 seam", np.isclose(ws.apply(seam)[0], 5.0), f"got {ws.apply(seam)[0]}")
try:
    points.bilinear_weights(np.array([40.0, 39.0]), LON, [41.0], [-122.0]); ok = False
except ValueError:
    ok = True
check("point outside the latitude range raises", ok)
LATC = LAT[:-1]  # what rollout's crop leaves: 720 rows
wc = points.bilinear_weights(LATC, LON, plat, plon)
check("works on the cropped 720-row grid", np.allclose(wc.apply(field[:-1]), want, atol=1e-9))


# ---------------------------------------------------------------- schedule --
print("\ninit_schedule -- covers the split's valid period, 00Z and 12Z")
s = hindcast.init_schedule("val")
check("first init 2024-12-30 12Z (its +36 h is 1 Jan 2025 00Z)",
      s[0] == datetime(2024, 12, 30, 12, tzinfo=UTC), f"got {s[0]}")
check("last init 2025-12-31 00Z (12Z would only reach 2026 at +12 h)",
      s[-1] == datetime(2025, 12, 31, 0, tzinfo=UTC), f"got {s[-1]}")
check("only 00Z and 12Z", all(t.hour in (0, 12) for t in s))
check("732 inits, 12 h apart", len(s) == 732 and all(b - a == timedelta(hours=12) for a, b in zip(s, s[1:])),
      f"got {len(s)}")


# -------------------------------------------------------------------- rows --
print("\nstep_rows -- bench.py's format, round-trips")
st = [{"station": "AAA", "lat": 38.0, "lon": -122.0}, {"station": "BBB", "lat": 39.0, "lon": -121.0}]
init = datetime(2025, 7, 13, 12, tzinfo=UTC)
rows = hindcast.step_rows([3.0, 0.0], [3.0, 0.0], st, init, init + timedelta(hours=24))
check("one row per station", len(rows) == 2)
check("south-westerly: u=v=3 -> 225 deg, 4.243 m/s",
      rows[0]["dir_deg_from"] == 225.0 and abs(rows[0]["speed_ms"] - 4.243) < 1e-3, f"{rows[0]}")
check("dead calm writes direction 0, not NaN", rows[1]["dir_deg_from"] == 0.0 and rows[1]["speed_ms"] == 0.0)
check("lead 24", rows[0]["lead_hours"] == 24.0)
with tempfile.TemporaryDirectory() as d:
    p = hindcast.out_path(d, init)
    check("path is <dir>/aurora15/<year>/<init>.csv.gz", p.endswith("aurora15/2025/2025-07-13T12.csv.gz"), p)
    bench.write_points(rows, p)
    back = bench.read_points(p)
    check("round-trips through bench.read_points", len(back) == 2 and back[0]["lead_hours"] == 24.0
          and back[0]["station"] == "AAA")


# ------------------------------------------------------------- build_batch --
print("\nbuild_batch -- Aurora 1.5 Batch layout (tiny synthetic grid)")
import era5_v1p5 as E
lat = np.arange(90, -90.1, -30.0); lon = np.arange(0, 360, 30.0)
H, W = len(lat), len(lon)
def state(val):
    return ({k: np.full((H, W), val, np.float32) for k in E.SURF},
            {k: np.full((len(E.PRESSURE_LEVELS), H, W), val, np.float32) for k in E.ATMOS})
static = {"lsm": np.zeros((H, W), np.float32), "z": np.ones((H, W), np.float32)}
t1 = datetime(2025, 7, 13, 12, tzinfo=UTC)
b = E.build_batch(state(1.0), state(2.0), t1 - E.HISTORY, t1, lat, lon, static)
check("all 18 surface inputs + insolation", set(b.surf_vars) == set(E.SURF) | {"insolation"},
      f"{sorted(b.surf_vars)}")
check("surface shape (1, 2, H, W)", tuple(b.surf_vars["10u"].shape) == (1, 2, H, W))
check("history order: [t-6h, t]", float(b.surf_vars["2t"][0, 0, 0, 0]) == 1.0 and float(b.surf_vars["2t"][0, 1, 0, 0]) == 2.0)
check("atmos shape (1, 2, 13, H, W)", tuple(b.atmos_vars["z"].shape) == (1, 2, 13, H, W))
check("insolation shape (1, 2, H, W)", tuple(b.surf_vars["insolation"].shape) == (1, 2, H, W))
check("metadata time is the init (naive UTC)", b.metadata.time[0] == datetime(2025, 7, 13, 12))
check("levels are the 13 standard ones", b.metadata.atmos_levels == tuple(E.PRESSURE_LEVELS))
# Read the declared variables off the constructor defaults: building the real
# 1.3B-parameter model just to look at a tuple takes minutes on a laptop.
import inspect
from aurora import AuroraV1p5
sig = inspect.signature(AuroraV1p5.__init__).parameters
need = [v for v in sig["surf_vars"].default if v not in sig["output_only_surf_vars"].default]
check("covers every input surf var AuroraV1p5 declares", set(need) <= set(b.surf_vars),
      f"missing {set(need) - set(b.surf_vars)}")
check("covers every atmos var AuroraV1p5 declares", set(sig["atmos_vars"].default) == set(b.atmos_vars))


# ---------------------------------------------------------- run_init glue ---
print("\nrun_init -- glue, with a fake rollout and source")
import aurora, dataclasses, torch
from aurora import Batch, Metadata

class FakeSource:
    lat, lon = LAT, LON
    def fields(self, t):
        return ({k: np.zeros((len(LAT), len(LON)), np.float32) for k in E.SURF},
                {k: np.zeros((13, len(LAT), len(LON)), np.float32) for k in E.ATMOS})

def fake_rollout(model, batch, schedule):
    base = batch.metadata.time[0]
    leads = [6 * k + f for k, sub in enumerate(schedule) for f in sub]
    u = torch.from_numpy(np.broadcast_to(LATC[:, None], (len(LATC), len(LON))).copy())[None, None]  # u = latitude
    v = torch.full_like(u, -2.0)
    for L in leads + [42]:  # one step past 36 h, which must be cut off
        yield Batch(surf_vars={"10u": u, "10v": v}, static_vars={}, atmos_vars={},
                    metadata=Metadata(lat=torch.from_numpy(LATC.copy()), lon=torch.from_numpy(LON.copy()),
                                      time=(base + timedelta(hours=L),), atmos_levels=(1000,)))

class FakeModel:
    variable_lead_time = True

real_rollout, real_build = hindcast.sparse_rollout, E.build_batch
hindcast.sparse_rollout = fake_rollout
E.build_batch = lambda prev, now, tp, tn, la, lo, stat: Batch(
    surf_vars={}, static_vars={}, atmos_vars={},
    metadata=Metadata(lat=torch.zeros(1), lon=torch.zeros(1), time=(tn.replace(tzinfo=None),), atmos_levels=(1000,)))
try:
    rows, tf, tm = hindcast.run_init(FakeModel(), FakeSource(), {}, init, st, lead_step=1, device="cpu")
    rows12, _, _ = hindcast.run_init(FakeModel(), FakeSource(), {}, init, st, lead_step=1, device="cpu", min_lead=12)
finally:
    hindcast.sparse_rollout, E.build_batch = real_rollout, real_build
leads = sorted({r["lead_hours"] for r in rows})
check("hourly leads 1..36, nothing past 36", leads == [float(h) for h in range(1, 37)], f"{leads[:3]}..{leads[-3:]}")
check("2 stations x 36 leads", len(rows) == 72, f"got {len(rows)}")
r = next(r for r in rows if r["station"] == "AAA" and r["lead_hours"] == 12.0)
want_u, want_v = 38.0, -2.0  # u = latitude of the station
check("interpolated from the prediction grid (u = station latitude)",
      abs(r["speed_ms"] - float(np.hypot(want_u, want_v))) < 1e-3, f"{r}")
check("valid = init + lead", r["valid_time_utc"] == (init + timedelta(hours=12)).isoformat())
leads12 = sorted({r["lead_hours"] for r in rows12})
check("min_lead=12: leads 12..36 only (the +6 h state step is not written)",
      leads12 == [float(h) for h in range(12, 37)], f"{leads12[:3]}..")


# ------------------------------------------------------ the lead schedule ---
print("\nfine_schedule + sparse_rollout -- skip unscored sub-leads, change nothing else")
fs = hindcast.fine_schedule(1, 12)
check("benchmark schedule: [6], [6], then hourly", fs == [[6], [6]] + [list(range(1, 7))] * 4, f"{fs}")
check("26 model calls instead of 36", sum(map(len, fs)) == 26)
check("min_lead=1 keeps every hour", hindcast.fine_schedule(1, 1) == [list(range(1, 7))] * 6)
check("six-hourly output", hindcast.fine_schedule(6, 12) == [[6]] * 6)
check("every step ends with +6 h (it advances the state)", all(sub[-1] == 6 for sub in fs))

# Compare with aurora.rollout on a tiny deterministic stand-in model whose
# output depends on the state AND the lead, so a wrong advance or a wrong lead
# shows up as a different number.
from aurora.rollout import rollout as aurora_rollout

class TinyModel(torch.nn.Module):
    patch_size = 2
    variable_lead_time = True
    timestep = timedelta(hours=6)
    def __init__(self):
        super().__init__(); self.w = torch.nn.Parameter(torch.tensor(0.5))
    def batch_transform_hook(self, b): return b
    def set_noise_accumulation(self, n): pass
    def apply_rollout_input_clipping(self, b): return b
    def forward(self, b, lead_times):
        lt = float(lead_times.flatten()[0])
        x = b.surf_vars["10u"]  # (1, 2, H, W): two history frames
        out = (self.w * x[:, -1:] + 0.1 * x[:, :1] + lt).detach()
        return Batch(surf_vars={"10u": out}, static_vars={}, atmos_vars={},
                     metadata=Metadata(lat=b.metadata.lat, lon=b.metadata.lon,
                                       time=(b.metadata.time[0] + timedelta(hours=lt),), atmos_levels=(1000,)))

tb = Batch(surf_vars={"10u": torch.arange(2 * 4 * 4, dtype=torch.float32).reshape(1, 2, 4, 4)},
           static_vars={}, atmos_vars={},
           metadata=Metadata(lat=torch.tensor([40.0, 39.0, 38.0, 37.0]), lon=torch.tensor([0.0, 1.0, 2.0, 3.0]),
                             time=(datetime(2025, 1, 1),), atmos_levels=(1000,)))
try:
    tm_ = TinyModel()
    ref = {p.metadata.time[0]: p.surf_vars["10u"] for p in aurora_rollout(tm_, tb, steps=6, fine_lead_times=list(range(1, 7)))}
    mine = {p.metadata.time[0]: p.surf_vars["10u"] for p in hindcast.sparse_rollout(tm_, tb, fs)}
    shared = [t for t in mine if t in ref]
    check("sparse_rollout yields 26 predictions", len(mine) == 26 and len(shared) == 26, f"{len(mine)}")
    check("identical to aurora.rollout at every kept lead",
          all(torch.equal(mine[t], ref[t]) for t in shared))
    check("leads 13..36 all present", all(datetime(2025, 1, 1) + timedelta(hours=h) in mine for h in range(12, 37)))
except Exception as e:
    check("sparse_rollout vs aurora.rollout ran", False, repr(e))


# ------------------------------------------------------------ NaN guards ---
print("\nNaN guards -- ERA5 sea ice is NaN over land; Aurora must never see a NaN")
ci = np.full((4, 4), np.nan, np.float32); ci[0, 0] = 0.3
filled = E.fill_nans({"ci": ci, "2t": np.ones((4, 4), np.float32)})
check("sea-ice NaN over land -> 0, real values kept", filled["ci"][1, 1] == 0 and np.isclose(filled["ci"][0, 0], 0.3))
try:
    E.fill_nans({"2t": np.array([1.0, np.nan], np.float32)}); check("any other NaN refused", False)
except ValueError as e:
    check("any other NaN refused, by name", "2t" in str(e), str(e))

def nan_rollout(model, batch, schedule):
    base = batch.metadata.time[0]
    u = torch.full((1, 1, len(LATC), len(LON)), float("nan"))
    yield Batch(surf_vars={"10u": u, "10v": u}, static_vars={}, atmos_vars={},
                metadata=Metadata(lat=torch.from_numpy(LATC.copy()), lon=torch.from_numpy(LON.copy()),
                                  time=(base + timedelta(hours=12),), atmos_levels=(1000,)))
real_rollout, real_build = hindcast.sparse_rollout, E.build_batch
hindcast.sparse_rollout = nan_rollout
E.build_batch = lambda prev, now, tp, tn, la, lo, stat: Batch(
    surf_vars={}, static_vars={}, atmos_vars={},
    metadata=Metadata(lat=torch.zeros(1), lon=torch.zeros(1), time=(tn.replace(tzinfo=None),), atmos_levels=(1000,)))
try:
    hindcast.run_init(FakeModel(), FakeSource(), {}, init, st, lead_step=1, device="cpu", min_lead=12)
    check("NaN forecast is refused, not written", False)
except ValueError as e:
    check("NaN forecast is refused, not written", "non-finite" in str(e), str(e))
finally:
    hindcast.sparse_rollout, E.build_batch = real_rollout, real_build

# ------------------------------------------------------------- thin_days ---
print("\nthin_days -- the GPU-time fallback")
full = hindcast.init_schedule("val")
half = hindcast.thin_days(full, 2)
check("every=1 keeps the whole schedule", hindcast.thin_days(full, 1) == full)
check("every=2 keeps half the days, with both 00 and 12 UTC",
      abs(len(half) - len(full) / 2) <= 2 and {t.hour for t in half} == {0, 12}, f"{len(half)}")
check("a kept day keeps both its inits", all(sum(1 for u in half if u.date() == t.date()) == 2
                                              for t in half if full[0].date() < t.date() < full[-1].date()))
check("every=3: one day in three, every month still present",
      len({t.date() for t in hindcast.thin_days(full, 3)}) <= len({t.date() for t in full}) // 3 + 1
      and len({t.month for t in hindcast.thin_days(full, 3)}) == 12)

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
