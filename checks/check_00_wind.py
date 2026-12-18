"""Module 0 checker -- run:  .venv/bin/python checks/check_00_wind.py

Verifies wind.py against the meteorological convention. These cases ARE the
spec: if you disagree with one, work out the physics on paper before changing
your code -- the convention is not negotiable, it is what every dataset in this
project (Aurora, ASOS, HRRR, NBM) already uses.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import numpy as np
    from wind import wind_from_uv, uv_from_wind
except ImportError as e:
    sys.exit(f"FAIL: {e}\n  -> create wind.py with wind_from_uv() and uv_from_wind()")

TOL = 1e-6
passed = failed = 0

def check(name, got, want):
    global passed, failed
    got_t = tuple(float(np.asarray(g).item()) for g in got) if isinstance(got, tuple) else (float(got),)
    want_t = tuple(float(w) for w in want) if isinstance(want, tuple) else (float(want),)
    if len(got_t) != len(want_t):
        failed += 1; print(f"  FAIL {name}: returned {len(got_t)} values, expected {len(want_t)}"); return
    ok = all(abs(g - w) < 1e-4 for g, w in zip(got_t, want_t))
    if ok:
        passed += 1; print(f"  ok   {name}")
    else:
        failed += 1
        print(f"  FAIL {name}\n         got  {tuple(round(g,4) for g in got_t)}"
              f"\n         want {tuple(round(w,4) for w in want_t)}")

print("\nwind_from_uv -- components to (speed, direction FROM)")
# A wind blowing TOWARD the south (v negative) comes FROM the north = 0 deg.
check("still air, moving south  -> from N (0)",    wind_from_uv(0.0, -5.0), (5.0, 0.0))
check("moving west              -> from E (90)",   wind_from_uv(-5.0, 0.0), (5.0, 90.0))
check("moving north             -> from S (180)",  wind_from_uv(0.0, 5.0),  (5.0, 180.0))
check("moving east              -> from W (270)",  wind_from_uv(5.0, 0.0),  (5.0, 0270.0))
check("moving NE                -> from SW (225)", wind_from_uv(3.0, 3.0),  (4.2426, 225.0))
check("moving SE                -> from NW (315)", wind_from_uv(3.0, -3.0), (4.2426, 315.0))

print("\nuv_from_wind -- (speed, direction FROM) to components")
check("from N (0)    -> moving south", uv_from_wind(5.0, 0.0),   (0.0, -5.0))
check("from E (90)   -> moving west",  uv_from_wind(5.0, 90.0),  (-5.0, 0.0))
check("from S (180)  -> moving north", uv_from_wind(5.0, 180.0), (0.0, 5.0))
check("from W (270)  -> moving east",  uv_from_wind(5.0, 270.0), (5.0, 0.0))

print("\nrange -- direction must land in [0, 360)")
for u, v in [(-0.001, -5.0), (0.001, -5.0), (-3.0, -4.0), (-0.5, -9.0)]:
    _, d = wind_from_uv(u, v)
    d = float(np.asarray(d).item())
    global_ok = 0.0 <= d < 360.0
    passed += global_ok; failed += (not global_ok)
    print(f"  {'ok  ' if global_ok else 'FAIL'} u={u:+.3f} v={v:+.3f} -> {d:8.3f} deg"
          + ("" if global_ok else "   <- outside [0, 360); check your wrapping"))

print("\nround trip -- uv -> wind -> uv must be lossless")
rng = np.random.default_rng(0)
u0, v0 = rng.normal(size=64) * 8, rng.normal(size=64) * 8
try:
    s, d = wind_from_uv(u0, v0)
    u1, v1 = uv_from_wind(s, d)
    err = float(np.max(np.abs(np.array(u1) - u0) + np.abs(np.array(v1) - v0)))
    if err < 1e-9:
        passed += 1; print(f"  ok   64 random vectors, max error {err:.2e}")
    else:
        failed += 1; print(f"  FAIL max round-trip error {err:.3e}\n"
                           "         -> your two functions are not exact inverses")
except Exception as e:
    failed += 1
    print(f"  FAIL vectorised call raised {type(e).__name__}: {e}\n"
          "         -> use np.arctan2/np.hypot/np.radians so arrays work, not the math module")

print("\nedge case -- calm air")
try:
    s, d = wind_from_uv(0.0, 0.0)
    print(f"  note speed={float(np.asarray(s).item()):.1f}, direction={float(np.asarray(d).item()):.1f} deg"
          "  (not graded -- but be ready to say why this value is safe)")
except Exception as e:
    print(f"  note calm raised {type(e).__name__} -- a valid choice if you handle it upstream")

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
