"""Benchmark checker -- run:  .venv/bin/python checks/check_04_bench.py

Locks in what the NorCal benchmark adds on top of score.py:
  * the bisect join in score.join_obs agrees with a brute-force nearest scan
  * bench.summarize's headline numbers ARE score.score's numbers
  * evaluate() filters by split, lead window and known station
  * climatology averages direction as a vector (350 and 10 -> north)
  * persistence uses the ob nearest T-24h, and skips when there is none
"""
import sys, os, random, tempfile
from datetime import datetime, timedelta, timezone
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import score, bench, baselines
from obs import write_obs

passed = failed = 0

def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1; print(f"  ok   {name}")
    else:
        failed += 1; print(f"  FAIL {name}" + (f"\n         {detail}" if detail else ""))

def close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) < tol

UTC = timezone.utc

def ob(t, speed, direction, station="AAA"):
    return {"station": station, "valid_time_utc": t.isoformat(), "lat": 38.0, "lon": -122.0,
            "height_m": 10.0, "speed_ms": speed, "dir_deg_from": direction}

def pt(t, speed, direction, lead=24.0, station="AAA", model="m"):
    return {"model": model, "station": station, "init_time_utc": "",
            "lead_hours": lead, "valid_time_utc": t.isoformat(),
            "speed_ms": speed, "dir_deg_from": direction}


# ---------------------------------------------------------- bisect join ----
print("\njoin_obs -- bisect agrees with a brute-force nearest scan")
rnd = random.Random(1)
t0 = datetime(2025, 3, 1, tzinfo=UTC)
obs = [ob(t0 + timedelta(minutes=rnd.randrange(0, 60 * 24 * 10)), rnd.uniform(0, 10), rnd.uniform(1, 359))
       for _ in range(300)]
fc = [pt(t0 + timedelta(hours=h), 5.0, 180.0) for h in range(24 * 10)]

def brute(fc_rows, ob_rows, tol=score.MATCH_TOL_MINUTES):
    out = {}
    for f in fc_rows:
        ft = datetime.fromisoformat(f["valid_time_utc"])
        best = None
        for o in sorted(ob_rows, key=lambda o: o["valid_time_utc"]):
            m = (datetime.fromisoformat(o["valid_time_utc"]) - ft).total_seconds() / 60
            if best is None or abs(m) < abs(best[0]):
                best = (m, o)
        if best and abs(best[0]) <= tol:
            out[f["valid_time_utc"]] = best[1]["valid_time_utc"]
    return out

got = {p["valid_time_utc"]: p["obs_time_utc"] for p in score.join_obs(fc, obs)}
want = brute(fc, obs)
check(f"same {len(want)} matches as brute force", got == want,
      f"{len(set(got.items()) ^ set(want.items()))} differences")


# ------------------------------------------------------ summarize = score ---
print("\nsummarize -- headline metrics are score.score's, plus CIs")
pairs = score.join_obs(fc, obs)
for p in pairs:
    p["day"] = p["valid_time_utc"][:10]
m_score = score.score(pairs)
m_bench = bench.summarize(pairs, n_boot=200)
for k in ("n_matched", "n_dir_scored", "dir_mae", "dir_bias", "speed_mae", "speed_bias", "vector_rmse"):
    check(f"{k} identical", m_score[k] == m_bench[k] or close(m_score[k], m_bench[k]),
          f"score={m_score[k]} bench={m_bench[k]}")
ci = m_bench.get("dir_mae_ci")
check("dir_mae CI brackets the estimate", ci and ci[0] <= m_bench["dir_mae"] <= ci[1], f"{ci}")
check("day count reported", m_bench.get("n_days") == len({p["day"] for p in pairs}))
check("empty group does not crash", bench.summarize([])["n_matched"] == 0)


# ---------------------------------------------------------------- evaluate --
print("\nevaluate -- split, lead and station filters")
with tempfile.TemporaryDirectory() as d:
    # one ob per hour in early Feb 2025 (val split) at station AAA
    hrs = [datetime(2025, 2, 1, tzinfo=UTC) + timedelta(hours=h, minutes=-7) for h in range(1, 49)]
    write_obs([ob(t, 4.0, 200.0) for t in hrs], os.path.join(d, "AAA_2025.csv"))
    stations = [{"station": "AAA", "role": "heldout"}]
    vt = datetime(2025, 2, 1, 10, tzinfo=UTC)
    pts = [
        pt(vt, 4.0, 210.0, lead=24.0),                      # kept
        pt(vt, 4.0, 210.0, lead=6.0),                       # lead outside 12-36 -> dropped
        pt(vt, 4.0, 210.0, lead=None),                      # no lead (climatology) -> kept
        pt(vt, 4.0, 210.0, station="ZZZ"),                  # unknown station -> dropped
        pt(datetime(2024, 6, 1, 10, tzinfo=UTC), 4.0, 210.0),  # train split -> dropped
    ]
    ev = bench.evaluate(pts, "val", stations, obs_dir=d)
    check("kept exactly the 2 eligible forecasts", len(ev) == 2, f"got {len(ev)}")
    check("pairs tagged with role/season/day",
          ev and ev[0]["role"] == "heldout" and ev[0]["season"] == "DJF" and ev[0]["day"] == "2025-02-01",
          f"{ev[:1]}")


# ------------------------------------------------------------- baselines ---
print("\nbaselines -- climatology and persistence")
with tempfile.TemporaryDirectory() as d:
    # train year: every July 15:53 ob alternates 350 / 10 deg -> vector mean is north
    train = []
    for day in range(1, 31):
        t = datetime(2023, 7, day, 15, 53, tzinfo=UTC)
        train.append(ob(t, 3.0 if day % 2 else 5.0, 350.0 if day % 2 else 10.0))
    write_obs(train, os.path.join(d, "AAA_2023.csv"))
    # val year: two consecutive July days at the same hour
    val = [ob(datetime(2025, 7, 10, 15, 53, tzinfo=UTC), 6.0, 270.0),
           ob(datetime(2025, 7, 11, 15, 53, tzinfo=UTC), 2.0, 90.0)]
    write_obs(val, os.path.join(d, "AAA_2025.csv"))

    clim = baselines.climatology("AAA", d)
    jul = [r for r in clim if r["valid_time_utc"].startswith("2025-07-10T16")]
    check("climatology forecast exists for the 16Z val hour", len(jul) == 1, f"{clim[:2]}")
    if jul:
        dd = jul[0]["dir_deg_from"]
        check("350 & 10 average to north, not south", min(dd, 360 - dd) < 10, f"got {dd} (unequal speeds tilt it a few degrees toward the 5 m/s 10-deg wind; south would be ~180)")
        check("speed is the scalar mean (4.0), not the shrunken vector mean",
              close(jul[0]["speed_ms"], 4.0, 1e-3), f"got {jul[0]['speed_ms']}")

    pers = baselines.persistence24("AAA", d)
    nxt = [r for r in pers if r["valid_time_utc"].startswith("2025-07-11T16")]
    check("persistence for 7/11 16Z = the 7/10 ob", len(nxt) == 1 and nxt[0]["dir_deg_from"] == 270.0,
          f"{pers}")
    check("no persistence for 7/10 (no ob 24 h earlier)",
          not any(r["valid_time_utc"].startswith("2025-07-10") for r in pers))

# --------------------------------------------------- nearest climatology ---
print("\nclimatology_nearest -- borrows from the nearest OTHER TRAINING station")
with tempfile.TemporaryDirectory() as d:
    st = [
        {"station": "TGT", "role": "heldout", "lat": 38.00, "lon": -122.00},
        {"station": "HLD", "role": "heldout", "lat": 38.01, "lon": -122.00},  # closest, but held out
        {"station": "NEA", "role": "train",   "lat": 38.10, "lon": -122.00},  # ~11 km: the answer
        {"station": "FAR", "role": "train",   "lat": 39.00, "lon": -122.00},  # ~111 km
        {"station": "NOD", "role": "train",   "lat": 38.05, "lon": -122.00},  # closer, but no obs on disk
    ]
    def year(sid, yr, direction):
        rows = [ob(datetime(yr, 7, day, 15, 53, tzinfo=UTC), 4.0, direction, station=sid)
                for day in range(1, 31)]
        write_obs(rows, os.path.join(d, f"{sid}_{yr}.csv"))
    year("TGT", 2022, 90.0); year("TGT", 2025, 90.0)   # target's own history: east
    year("HLD", 2022, 0.0)                              # held-out neighbour: north
    year("NEA", 2022, 270.0)                            # nearest training station: west
    year("FAR", 2022, 180.0)                            # far training station: south

    src, km = baselines.nearest_train_station("TGT", st, d)
    check("picks NEA: skips the held-out neighbour and the station with no obs",
          src and src["station"] == "NEA", f"got {src and src['station']}")
    check("distance ~11 km", km and 10 < km < 12.5, f"got {km}")
    src_self, _ = baselines.nearest_train_station("NEA", st, d)
    check("never borrows from itself", src_self and src_self["station"] != "NEA",
          f"got {src_self and src_self['station']}")

    near = baselines.climatology_nearest("TGT", st, d)
    check("forecasts at the TARGET's own 2025 hours", len(near) == 30 and
          all(r["station"] == "TGT" and r["valid_time_utc"].startswith("2025-07") for r in near),
          f"{len(near)} rows: {near[:1]}")
    check("uses NEA's wind (west), not the target's own (east)",
          near and all(abs(r["dir_deg_from"] - 270.0) < 0.5 for r in near),
          f"{near[:1]}")
    check("labelled climatology_nearest", near and near[0]["model"] == "climatology_nearest")

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
