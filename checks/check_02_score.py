"""Module 2 checker -- run:  .venv/bin/python checks/check_02_score.py

Feeds score.py a fixture forecast + obs pair containing every trap the real
join produces, and checks the metrics that come out. The fixture IS the spec.

Sections run easiest-first, so you can build score.py one function at a time
and watch the checker go green in stages.

Decisions this fixture locks in (agreed 2026-09-10):
  * join on NEAREST HOUR, within MATCH_TOL_MINUTES
  * angular differences WRAP into [-180, 180)
  * the direction speed floor is applied to the OBSERVED speed
"""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

try:
    import score
except ImportError as e:
    sys.exit(f"FAIL: {e}\n  -> create score.py (see the section list below)")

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
    """Fetch a function from score.py, or mark the whole section unbuilt."""
    global failed
    fn = getattr(score, name, None)
    if fn is None:
        failed += 1
        print(f"  FAIL {name}() is not defined yet -- skipping this section")
    return fn


# ---------------------------------------------------------------- fixtures --
# Forecast CSV in the schema the Aurora tests emit (see README). Two rows are
# neighbouring grid cells with is_site_cell=0 and deliberately absurd values:
# if they leak into the metrics, every number below moves.
FORECAST_CSV = """model,lead_hours,valid_time_utc,lat,lon,is_site_cell,speed_ms,dir_deg_from
AuroraPretrained,13,2025-07-14T01:00:00+00:00,38.50,-122.75,1,5.0,10.0
AuroraPretrained,13,2025-07-14T01:00:00+00:00,38.75,-122.50,0,99.0,45.0
AuroraPretrained,14,2025-07-14T02:00:00+00:00,38.50,-122.75,1,6.0,180.0
AuroraPretrained,14,2025-07-14T02:00:00+00:00,38.75,-122.50,0,99.0,45.0
AuroraPretrained,15,2025-07-14T03:00:00+00:00,38.50,-122.75,1,4.0,100.0
AuroraPretrained,16,2025-07-14T04:00:00+00:00,38.50,-122.75,1,1.0,180.0
AuroraPretrained,17,2025-07-14T05:00:00+00:00,38.50,-122.75,1,7.0,220.0
"""

def ob(hh, mm, speed, direction, height=10.0):
    return {"station": "STS",
            "valid_time_utc": f"2025-07-14T{hh:02d}:{mm:02d}:00+00:00",
            "lat": 38.5037, "lon": -122.8110, "height_m": height,
            "speed_ms": speed, "dir_deg_from": direction}

# ASOS reports at :53, Aurora is valid on the hour -- nothing matches exactly.
OBS = [
    ob(0, 53, 4.0, 350.0),   # -> 01:00. wraparound: 10 vs 350 is 20 deg, not 340
    ob(1, 53, 5.0, 190.0),   # -> 02:00. negative direction error
    ob(2, 53, 0.5, 300.0),   # -> 03:00. BELOW the 1 m/s floor: no direction score
    ob(3, 53, 2.0, 170.0),   # -> 04:00. negative speed error
    ob(8, 53, 5.0, 100.0),   # nothing within tolerance -- must not be scored
]
# 05:00 forecast has no ob within tolerance either (nearest is 03:53, 67 min).


# ------------------------------------------------------------ angular_diff --
print("\nangular_diff -- differences must wrap the 0/360 seam")
angular_diff = need("angular_diff")
if angular_diff:
    check("10 - 350 = +20 (not -340)", close(angular_diff(10.0, 350.0), 20.0),
          f"got {angular_diff(10.0, 350.0)}. Try (a - b + 180) % 360 - 180.")
    check("350 - 10 = -20", close(angular_diff(350.0, 10.0), -20.0),
          f"got {angular_diff(350.0, 10.0)}")
    check("359 - 1 = -2", close(angular_diff(359.0, 1.0), -2.0),
          f"got {angular_diff(359.0, 1.0)}")
    check("90 - 90 = 0", close(angular_diff(90.0, 90.0), 0.0))
    check("0 vs 180 is 180 apart", close(abs(angular_diff(0.0, 180.0)), 180.0),
          f"got {angular_diff(0.0, 180.0)}; sign at the seam is your call, "
          "magnitude is not")
    check("result always within [-180, 180]",
          all(-180.0 <= angular_diff(float(a), float(b)) <= 180.0
              for a in range(0, 360, 37) for b in range(0, 360, 53)))


# ----------------------------------------------------------- adjust_speed ---
print("\nadjust_speed -- log law, only fires when the heights differ")
adjust_speed = need("adjust_speed")
if adjust_speed:
    check("10 m -> 10 m is exactly identity", close(adjust_speed(5.0, 10.0, 10.0), 5.0, 1e-12),
          f"got {adjust_speed(5.0, 10.0, 10.0)}. ln(z/z0)/ln(z/z0) is 1: ASOS and "
          "Aurora are both at 10 m, so this must not perturb the common case.")
    check("10 m -> 30 m with z0=0.03 lifts 5.0 to 5.9456",
          close(adjust_speed(5.0, 10.0, 30.0), 5.945588953912736, 1e-9),
          f"got {adjust_speed(5.0, 10.0, 30.0)}; want u * ln(30/z0) / ln(10/z0)")
    check("going down reverses it", close(adjust_speed(5.945588953912736, 30.0, 10.0), 5.0, 1e-9))
    check("calm stays calm", close(adjust_speed(0.0, 10.0, 30.0), 0.0))
    check("ROUGHNESS_Z0_M is a named constant, not a magic number",
          hasattr(score, "ROUGHNESS_Z0_M"),
          "z0 is a real modelling assumption (0.03 m = open terrain). Name it.")


# --------------------------------------------------------- parse_forecast ---
print("\nparse_forecast -- site cell only")
parse_forecast = need("parse_forecast")
rows = None
if parse_forecast:
    rows = parse_forecast(FORECAST_CSV)
    check("kept only the 5 is_site_cell rows", len(rows) == 5,
          f"got {len(rows)}. The two is_site_cell=0 neighbours must be dropped.")
    if rows:
        check("no 99 m/s neighbour leaked in",
              all(r["speed_ms"] < 50 for r in rows),
              "a neighbouring grid cell is in your output")
        check("lead_hours kept as a number",
              isinstance(rows[0].get("lead_hours"), (int, float)),
              f"got {type(rows[0].get('lead_hours')).__name__}; module 4 groups by lead")
        check("speed/direction are floats",
              isinstance(rows[0].get("speed_ms"), float)
              and isinstance(rows[0].get("dir_deg_from"), float))


# ---------------------------------------------------------------- join_obs --
print("\njoin_obs -- nearest hour, within tolerance")
join_obs = need("join_obs")
pairs = None
if join_obs and rows:
    pairs = join_obs(rows, OBS)
    check("matched exactly 4 pairs", len(pairs) == 4,
          f"got {len(pairs)}. Expected: 01,02,03,04 matched; the 05:00 forecast "
          f"and the 08:53 ob have nothing within tolerance. If you got 0, you are "
          f"comparing timestamps for equality -- :53 never equals :00.")
    if pairs and len(pairs) == 4:
        check("pairs sorted by valid time",
              [p["valid_time_utc"] for p in pairs] == sorted(p["valid_time_utc"] for p in pairs))
        check("the 05:00 forecast was dropped",
              not any("05:00" in p["valid_time_utc"] for p in pairs))
        first = pairs[0]
        check("pair carries both sides",
              close(first.get("fcst_speed_ms"), 5.0) and close(first.get("obs_speed_ms"), 4.0),
              f"got fcst={first.get('fcst_speed_ms')}, obs={first.get('obs_speed_ms')}")
        check("pair carries obs height (score needs it for the log law)",
              close(first.get("obs_height_m"), 10.0),
              f"got {first.get('obs_height_m')}")
        check("00:53 matched forward to 01:00, 7 minutes away",
              close(abs(first.get("dt_minutes", 999)), 7.0),
              f"got dt_minutes={first.get('dt_minutes')}. Nearest hour, not "
              "the hour it falls inside (that would be 53 minutes).")
    elif pairs:
        print("\n  what you returned:")
        for p in pairs:
            print(f"    {p}")


# -------------------------------------------------------------------- score --
print("\nscore -- the Healdsburg metrics")
score_fn = need("score")
if score_fn and pairs and len(pairs) == 4:
    m = score_fn(pairs)
    check("n_matched = 4", m.get("n_matched") == 4, f"got {m.get('n_matched')}")
    check("n_dir_scored = 3 (the 0.5 m/s ob has no usable direction)",
          m.get("n_dir_scored") == 3,
          f"got {m.get('n_dir_scored')}. Floor on the OBSERVED speed at 1 m/s.")
    check("dir_mae = 13.333", close(m.get("dir_mae"), 13.333333333333334, 1e-6),
          f"got {m.get('dir_mae')}. 50.0 means the sub-floor ob (160 deg off) is "
          "still in there; 126.7 means your differences are not wrapping.")
    check("dir_median = 10.0", close(m.get("dir_median"), 10.0),
          f"got {m.get('dir_median')} (median of |20|, |-10|, |10|)")
    check("dir_bias = +6.667 (signed, not absolute)",
          close(m.get("dir_bias"), 6.666666666666667, 1e-6),
          f"got {m.get('dir_bias')}. If this equals dir_mae you took abs() too early "
          "-- bias is the systematic offset and must keep its sign.")
    check("speed_bias = 1.125 (all 4 pairs, no floor)",
          close(m.get("speed_bias"), 1.125),
          f"got {m.get('speed_bias')}. Speed is scored on every matched pair; the "
          "1 m/s floor gates direction only.")
    check("speed_mae = 1.625", close(m.get("speed_mae"), 1.625),
          f"got {m.get('speed_mae')}")
    check("vector_rmse = 2.5687", close(m.get("vector_rmse"), 2.56872387864704, 1e-9),
          f"got {m.get('vector_rmse')}. Convert both sides with wind.uv_from_wind, "
          "then sqrt(mean(du^2 + dv^2)) over all 4 pairs -- do not rewrite the trig.")
    check("SPEED_FLOOR_MS is a named constant", hasattr(score, "SPEED_FLOOR_MS"))


# ------------------------------------------------------- mast height case ---
print("\nheight mismatch -- the log law actually fires end to end")
if join_obs and score_fn and parse_forecast:
    mast_fc = ("model,lead_hours,valid_time_utc,lat,lon,is_site_cell,speed_ms,dir_deg_from\n"
               "AuroraPretrained,13,2025-07-14T01:00:00+00:00,38.50,-122.75,1,5.0,100.0\n")
    mast_obs = [ob(0, 53, 6.0, 100.0, height=30.0)]
    mp = join_obs(parse_forecast(mast_fc), mast_obs)
    if len(mp) == 1:
        mm = score_fn(mp)
        check("forecast lifted 10 m -> 30 m before comparison",
              close(mm.get("speed_bias"), -0.05441104608726377, 1e-9),
              f"got {mm.get('speed_bias')}. Expected -0.0544 (5.0 at 10 m becomes "
              "5.9456 at 30 m, vs a 6.0 ob). -1.0 means no adjustment was applied; "
              "+0.945 means you adjusted the observation instead of the forecast -- "
              "the ob is truth, adjust the forecast to meet it.")
        check("direction untouched by the height adjustment",
              close(mm.get("dir_mae"), 0.0))
    else:
        check("mast pair joined", False, f"got {len(mp)} pairs, expected 1")

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
