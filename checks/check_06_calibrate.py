"""Calibration-floor checker -- run:  .venv/bin/python checks/check_06_calibrate.py

A synthetic world where the right answer is known: every forecast is the
observed wind ROTATED by +30 degrees and at HALF speed. Rotation and scaling are
linear in (u, v), so ridge MOS should undo them almost exactly.
  * corrected direction and speed errors collapse at a training station
  * a held-out station gets the pooled model (and still improves)
  * fitting and applying on the same split is refused
  * ridge itself: recovers a known linear map; lambda chosen by blocked CV
"""
import sys, os, math, random, tempfile
from datetime import datetime, timedelta, timezone
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

import calibrate, score
from obs import write_obs

passed = failed = 0

def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1; print(f"  ok   {name}")
    else:
        failed += 1; print(f"  FAIL {name}" + (f"\n         {detail}" if detail else ""))

UTC = timezone.utc


# ------------------------------------------------------------------- ridge ---
print("\nridge -- closed form, intercept, blocked CV")
rng = np.random.default_rng(0)
X = rng.normal(size=(500, 3)); B = np.array([[1.0, -2.0], [0.5, 0.0], [0.0, 3.0]])
Y = X @ B + np.array([4.0, -1.0]) + 0.01 * rng.normal(size=(500, 2))
m = calibrate.ridge_fit(X, Y, 1e-6)
check("recovers coefficients", np.allclose(m[2], B, atol=0.01), f"{m[2]}")
check("recovers intercept", np.allclose(calibrate.ridge_predict(m, np.zeros((1, 3)))[0], [4.0, -1.0], atol=0.01))
groups = np.repeat(np.arange(10), 50)
check("CV picks a small lambda for clean data", calibrate.choose_lambda(X, Y, groups) <= 1.0)
Xn = rng.normal(size=(500, 3)); Yn = rng.normal(size=(500, 1))
check("CV picks a large lambda for pure noise", calibrate.choose_lambda(Xn, Yn, groups) >= 100.0)


# ---------------------------------------------------------- synthetic world --
print("\ncalibrate -- undoes a +30 deg rotation and half speed")

def obs_wind(t, station_seed):
    # A diurnal sea-breeze-like pattern plus noise, different per station.
    r = random.Random(hash((t.isoformat(), station_seed)) & 0xffffffff)
    d = (240 + 40 * math.sin(2 * math.pi * t.hour / 24) + r.gauss(0, 25)) % 360
    s = max(1.5, 4 + 2 * math.sin(2 * math.pi * (t.hour - 15) / 24) + r.gauss(0, 1))
    return s, d

with tempfile.TemporaryDirectory() as d:
    stations = [
        {"station": "AAA", "role": "train",   "lat": 38.0, "lon": -122.0},
        {"station": "BBB", "role": "train",   "lat": 38.2, "lon": -122.0},
        {"station": "HHH", "role": "heldout", "lat": 38.05, "lon": -122.0},
    ]
    points = []
    for k, s in enumerate(stations):
        for year, months in ((2022, range(1, 13)), (2025, range(1, 13)), (2026, range(1, 4))):
            rows = []
            t = datetime(year, months[0], 1, tzinfo=UTC)
            end = datetime(year, months[-1], 28, tzinfo=UTC)
            while t < end:
                sp, dr = obs_wind(t, k)
                rows.append({"station": s["station"], "valid_time_utc": (t - timedelta(minutes=7)).isoformat(),
                             "lat": s["lat"], "lon": s["lon"], "height_m": 10.0,
                             "speed_ms": sp, "dir_deg_from": dr})
                if year in (2025, 2026):
                    points.append({"model": "toy", "station": s["station"],
                                   "init_time_utc": (t - timedelta(hours=24)).isoformat(), "lead_hours": 24.0,
                                   "valid_time_utc": t.isoformat(),
                                   "speed_ms": 0.5 * sp, "dir_deg_from": (dr + 30) % 360})
                t += timedelta(hours=1)
            write_obs(rows, os.path.join(d, f"{s['station']}_{year}.csv"))

    out, report, pooled = calibrate.calibrate(points, stations, "val", ["test"], obs_dir=d)
    check("per-station fits for both training stations", set(report) == {"AAA", "BBB"}, f"{report}")
    check("only test-split forecasts come out",
          all(r["valid_time_utc"].startswith("2026") for r in out) and len(out) > 0)
    check("labelled toy_mos", out[0]["model"] == "toy_mos")

    def mae(station, rows):
        fc = [r for r in rows if r["station"] == station]
        o = []
        for y in (2026,):
            o += score.read_obs(os.path.join(d, f"{station}_{y}.csv"))
        m = score.score(score.join_obs(fc, o))
        return m["dir_mae"], m["speed_bias"]

    raw = [p for p in points if p["valid_time_utc"].startswith("2026")]
    for sid in ("AAA", "HHH"):
        d_raw, b_raw = mae(sid, raw)
        d_cal, b_cal = mae(sid, out)
        who = "training station" if sid == "AAA" else "held-out station (pooled model)"
        check(f"{who}: direction error {d_raw:.0f} -> {d_cal:.1f} deg", d_cal < 3.0 and d_raw > 25)
        check(f"{who}: speed bias {b_raw:+.2f} -> {b_cal:+.2f} m/s", abs(b_cal) < 0.15 and b_raw < -1.5)

    try:
        calibrate.calibrate(points, stations, "val", ["val", "test"], obs_dir=d); ok = False
    except ValueError:
        ok = True
    check("refuses to apply on the split it was fitted on", ok)

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
