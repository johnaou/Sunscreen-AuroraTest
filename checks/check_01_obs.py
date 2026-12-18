"""Module 1 checker -- run:  .venv/bin/python checks/check_01_obs.py

Feeds parse_asos() a small fixture containing every messy case the real
archive produces, and checks what survives. The fixture IS the spec.

Add --live to also hit the real archive (network required).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from datetime import datetime

try:
    from obs import parse_asos
except ImportError as e:
    sys.exit(f"FAIL: {e}\n  -> create obs.py with parse_asos(text)")

FIXTURE = """station,valid,lon,lat,elevation,drct,sknt
STS,2025-07-14 00:53,-122.8110,38.5037,31.35,250.00,10.00
STS,2025-07-14 01:53,-122.8110,38.5037,31.35,M,8.00
STS,2025-07-14 02:53,-122.8110,38.5037,31.35,240.00,M
STS,2025-07-14 03:53,-122.8110,38.5037,31.35,0.00,0.00
STS,2025-07-14 04:53,-122.8110,38.5037,31.35,0.00,8.00
STS,2025-07-14 05:53,-122.8110,38.5037,31.35,360.00,12.00
STS,2025-07-14 06:53,-122.8110,38.5037,31.35,270.00,3.00
"""

KNOT = 0.514444
passed = failed = 0

def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1; print(f"  ok   {name}")
    else:
        failed += 1; print(f"  FAIL {name}" + (f"\n         {detail}" if detail else ""))

rows = parse_asos(FIXTURE)
print(f"\nfixture has 7 records; parse_asos kept {len(rows)}")

print("\nfiltering -- which records survive")
check("kept exactly 3 rows", len(rows) == 3,
      f"got {len(rows)}. Expected: drop missing drct, missing sknt, calm (0/0), "
      f"and variable (0 with speed). Keep 250, 360 and 270.")
if len(rows) != 3:
    print(f"\n  what you returned:")
    for r in rows:
        print(f"    {r}")
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1)

times = [r["valid_time_utc"] for r in rows]
kept_hours = [t[11:13] for t in times]
check("dropped the 'M' rows (01:53, 02:53)", "01" not in kept_hours and "02" not in kept_hours)
check("dropped calm 0/0 (03:53)", "03" not in kept_hours)
check("dropped variable 0-with-speed (04:53)", "04" not in kept_hours)
check("KEPT the 360 northerly (05:53)", "05" in kept_hours,
      "drct=360 is a real north wind, not the calm sentinel. Test for the "
      "sentinel BEFORE normalising 360 -> 0, or you delete every northerly.")

print("\nvalues")
first = rows[0]
check("knots converted to m/s", abs(first["speed_ms"] - 10 * KNOT) < 1e-3,
      f"got speed_ms={first['speed_ms']}, expected {10*KNOT:.4f} (10 kt)")
check("direction preserved", abs(first["dir_deg_from"] - 250.0) < 1e-6,
      f"got {first['dir_deg_from']}, expected 250.0")
north = [r for r in rows if r["valid_time_utc"][11:13] == "05"]
if north:
    d = north[0]["dir_deg_from"]
    check("360 normalised into [0, 360)", 0.0 <= d < 360.0,
          f"got {d}; 360 should become 0.0")
check("height_m is 10.0 for ASOS", all(r["height_m"] == 10.0 for r in rows),
      f"got {sorted({r['height_m'] for r in rows})}")
check("lat/lon carried through", abs(first["lat"] - 38.5037) < 1e-3 and abs(first["lon"] + 122.8110) < 1e-3,
      f"got lat={first.get('lat')}, lon={first.get('lon')}")

print("\ntimestamps")
try:
    parsed = [datetime.fromisoformat(t) for t in times]
    check("valid_time_utc parses as ISO 8601", True)
    check("timestamps are timezone-aware (UTC)", all(p.tzinfo is not None for p in parsed),
          f"got naive datetimes: {times[0]!r}. Attach UTC explicitly -- module 2 "
          "matches forecasts to obs by absolute time and cannot guess a zone.")
    check("rows sorted by time", parsed == sorted(parsed))
except ValueError as e:
    check("valid_time_utc parses as ISO 8601", False, f"{e}  (got {times[0]!r})")

print("\nschema")
want = {"station", "valid_time_utc", "lat", "lon", "height_m", "speed_ms", "dir_deg_from"}
missing = want - set(first)
check("all canonical fields present", not missing, f"missing {sorted(missing)}")

if "--live" in sys.argv:
    print("\nlive archive fetch")
    try:
        from obs import fetch_asos
        text = fetch_asos("STS", datetime(2025, 7, 14), datetime(2025, 7, 15))
        live = parse_asos(text)
        check("fetched and parsed real STS data", len(live) > 10, f"only {len(live)} rows")
        print(f"       {len(live)} usable obs, first: {live[0]['valid_time_utc']}"
              f" {live[0]['speed_ms']} m/s from {live[0]['dir_deg_from']} deg")
    except Exception as e:
        check("live fetch", False, f"{type(e).__name__}: {e}")

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
