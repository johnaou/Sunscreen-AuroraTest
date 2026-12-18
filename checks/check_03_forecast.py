"""Module 3 checker -- run:  .venv/bin/python checks/check_03_forecast.py

Tests the PURE half of forecast.py: grid geometry, longitude frames, site-cell
flagging, timestamps and the row schema. No model, no checkpoint, no GPU, no
download -- extract_rows() takes plain numpy arrays, so this runs in
milliseconds on a synthetic 9x6 grid.

That split is the point. The rollout is slow and awkward to test; every bug you
are actually likely to write lives in the extraction.

The final section is an integration test: the rows must survive score.py's
parse_forecast -> join_obs -> score, proving module 3 feeds module 2 before a
checkpoint is ever loaded.
"""
import sys, os, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from datetime import datetime, timezone

import numpy as np

try:
    import forecast as F
except ImportError as e:
    sys.exit(f"FAIL: {e}\n  -> create forecast.py")

from wind import uv_from_wind

passed = failed = 0

def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1; print(f"  ok   {name}")
    else:
        failed += 1; print(f"  FAIL {name}" + (f"\n         {detail}" if detail else ""))

def close(a, b, tol=1e-6):
    return a is not None and abs(a - b) < tol

def need(name):
    global failed
    fn = getattr(F, name, None)
    if fn is None:
        failed += 1
        print(f"  FAIL {name}() is not defined yet -- skipping this section")
    return fn


# ---------------------------------------------------------------- fixtures --
# ERA5/Aurora latitude runs NORTH to SOUTH (descending) and longitude is 0..360.
# Both are easy to get backwards, so the fixture uses the real conventions.
LAT = np.arange(39.5, 37.49, -0.25)      # 9 values, descending
LON360 = np.arange(236.5, 237.76, 0.25)  # 6 values, 0..360 frame

SITE = (38.6230932, -122.8856340)        # Alexander Valley / Geyserville
STS = (38.5037, -122.8110)               # Santa Rosa ASOS -- a different cell

# Background: 1 m/s from due north everywhere, so any cell we did not set
# deliberately is instantly recognisable in the output.
U = np.zeros((LAT.size, LON360.size)); V = np.full((LAT.size, LON360.size), -1.0)
su, sv = uv_from_wind(5.0, 220.0); U[4, 2], V[4, 2] = float(su), float(sv)  # site cell
tu, tv = uv_from_wind(3.0, 100.0); U[4, 3], V[4, 3] = float(tu), float(tv)  # STS cell

VALID = datetime(2025, 7, 14, 1, 0, tzinfo=timezone.utc)


# ------------------------------------------------------- longitude frames ---
print("\nlongitude frames -- the grid is 0..360, everything else is -180..180")
to360, to180 = need("to_lon360"), need("to_lon180")
if to360 and to180:
    check("-122.8856 -> 237.1144", close(to360(-122.8856340), 237.1143660),
          f"got {to360(-122.8856340)}")
    check("237.0 -> -123.0", close(to180(237.0), -123.0), f"got {to180(237.0)}")
    check("237.25 -> -122.75", close(to180(237.25), -122.75))
    check("round trip is identity",
          all(close(to180(to360(x)), x) for x in (-122.88, -0.5, 0.0, 179.9, -179.9)))


# ---------------------------------------------------------- nearest_index ---
print("\nnearest_index -- site and station land in DIFFERENT cells")
nearest_index = need("nearest_index")
if nearest_index:
    iy, ix = nearest_index(LAT, LON360, SITE[0], to360(SITE[1]))
    check("site -> (38.50, 237.00)", (iy, ix) == (4, 2),
          f"got index ({iy},{ix}) = ({LAT[iy]}, {LON360[ix]}); expected (4,2). "
          "Remember latitude descends -- argmin on |lat - target| handles that, "
          "arithmetic on index order does not.")
    jy, jx = nearest_index(LAT, LON360, STS[0], to360(STS[1]))
    check("STS  -> (38.50, 237.25)", (jy, jx) == (4, 3),
          f"got ({jy},{jx}) = ({LAT[jy]}, {LON360[jx]})")
    check("they really are different cells", (iy, ix) != (jy, jx))


# ------------------------------------------------------------ extract_rows --
print("\nextract_rows -- the pure extraction, no torch required")
extract_rows = need("extract_rows")
rows = None
if extract_rows:
    rows = extract_rows(U, V, LAT, LON360, valid_time=VALID, lead_hours=13.0,
                        label="fixture", target_lat=SITE[0], target_lon=SITE[1])
    check("0.5 deg box around the site is 4x4 = 16 cells", len(rows) == 16,
          f"got {len(rows)}")
if rows:
    site_rows = [r for r in rows if r["is_site_cell"] == 1]
    check("exactly one cell flagged as the site", len(site_rows) == 1,
          f"got {len(site_rows)}. Compare grid INDICES, not rounded floats.")
    if len(site_rows) == 1:
        s = site_rows[0]
        check("site row is (38.50, -123.00)", close(s["lat"], 38.5) and close(s["lon"], -123.0),
              f"got ({s['lat']}, {s['lon']})")
        check("site speed 5.00 m/s", close(s["speed_ms"], 5.0, 1e-3), f"got {s['speed_ms']}")
        check("site direction 220 deg", close(s["dir_deg_from"], 220.0, 0.05),
              f"got {s['dir_deg_from']}. If this is 40, your direction is pointing "
              "where the wind GOES; import wind.py rather than re-deriving it.")
    check("output longitudes are signed, not 0..360",
          all(-180.0 <= r["lon"] <= 180.0 for r in rows),
          f"got lons like {rows[0]['lon']}; the grid frame leaked into the CSV")
    check("background cells untouched (1 m/s from due north)",
          sum(1 for r in rows if close(r["speed_ms"], 1.0, 1e-3)) == 14,
          "the two set cells should be the only non-background values")
    check("valid_time_utc is tz-aware ISO",
          "+00:00" in rows[0]["valid_time_utc"],
          f"got {rows[0]['valid_time_utc']!r}. score.join_obs subtracts this from "
          "an aware obs timestamp; naive raises TypeError and the join dies.")
    check("lead_hours is numeric", isinstance(rows[0]["lead_hours"], (int, float)))
    want = {"model", "lead_hours", "valid_time_utc", "lat", "lon",
            "is_site_cell", "speed_ms", "dir_deg_from"}
    check("schema matches score.parse_forecast", want <= set(rows[0]),
          f"missing {sorted(want - set(rows[0]))}")


# --------------------------------------------- flagging a different point ---
print("\nverification point is a parameter -- STS is 14.8 km from the site")
if extract_rows:
    sts_rows = extract_rows(U, V, LAT, LON360, valid_time=VALID, lead_hours=13.0,
                            label="fixture", target_lat=STS[0], target_lon=STS[1],
                            center_lat=SITE[0], center_lon=SITE[1])
    flagged = [r for r in sts_rows if r["is_site_cell"] == 1]
    check("box unchanged when only the target moves", len(sts_rows) == 16)
    check("exactly one cell flagged", len(flagged) == 1, f"got {len(flagged)}")
    if len(flagged) == 1:
        s = flagged[0]
        check("STS cell is (38.50, -122.75)", close(s["lat"], 38.5) and close(s["lon"], -122.75),
              f"got ({s['lat']}, {s['lon']})")
        check("and carries the STS values, not the site's",
              close(s["speed_ms"], 3.0, 1e-3) and close(s["dir_deg_from"], 100.0, 0.05),
              f"got {s['speed_ms']} m/s @ {s['dir_deg_from']} deg")

print("\ntarget outside the box is an error, not a silent miss")
if extract_rows:
    try:
        extract_rows(U, V, LAT, LON360, valid_time=VALID, lead_hours=13.0,
                     label="fixture", target_lat=45.0, target_lon=SITE[1],
                     center_lat=SITE[0], center_lon=SITE[1])
        check("raises when the target is not in the box", False,
              "returned rows with nothing flagged -- score.py would then see zero "
              "site cells and report an empty table, which looks like a result")
    except ValueError:
        check("raises when the target is not in the box", True)


# ------------------------------------------------------------ flag_site_cell --
print("\nflag_site_cell -- re-target an existing CSV without re-running the model")
flag_site_cell = need("flag_site_cell")
if flag_site_cell and rows:
    again = flag_site_cell([dict(r) for r in rows], STS[0], STS[1])
    f2 = [r for r in again if r["is_site_cell"] == 1]
    check("exactly one cell flagged after re-targeting", len(f2) == 1, f"got {len(f2)}")
    if len(f2) == 1:
        check("re-flagged to the STS cell", close(f2[0]["lon"], -122.75),
              f"got lon {f2[0]['lon']}")


# ------------------------------------------------------------------ as_utc --
print("\nas_utc -- Aurora hands back three different time types")
as_utc = need("as_utc")
if as_utc:
    check("np.datetime64 -> aware UTC",
          as_utc(np.datetime64("2025-07-14T01:00:00")).tzinfo is not None)
    check("naive datetime -> aware UTC",
          as_utc(datetime(2025, 7, 14, 1)).tzinfo is not None)
    check("already-aware passes through unchanged", as_utc(VALID) == VALID)


# ------------------------------------------------- integration with score ---
print("\nintegration -- module 3 output must be edible by module 2")
write_forecast = need("write_forecast")
if write_forecast and rows:
    import score as S
    tmp = os.path.join(tempfile.mkdtemp(), "fcst.csv")
    write_forecast(rows, tmp)
    parsed = S.parse_forecast(open(tmp).read())
    check("parse_forecast keeps the 1 site cell", len(parsed) == 1, f"got {len(parsed)}")

    obs = [{"station": "STS", "valid_time_utc": "2025-07-14T00:53:00+00:00",
            "lat": 38.5037, "lon": -122.8110, "height_m": 10.0,
            "speed_ms": 4.0, "dir_deg_from": 200.0}]
    pairs = S.join_obs(parsed, obs)
    check("join_obs matched the :53 ob to the :00 forecast", len(pairs) == 1,
          f"got {len(pairs)}. A TypeError here means a naive timestamp got written.")
    if pairs:
        check("dt_minutes = -7", close(pairs[0]["dt_minutes"], -7.0))
        m = S.score(pairs)
        check("dir_mae = 20 (220 forecast vs 200 observed)", close(m["dir_mae"], 20.0, 0.05),
              f"got {m['dir_mae']}")
        check("speed_bias = +1.0", close(m["speed_bias"], 1.0, 1e-3), f"got {m['speed_bias']}")

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
