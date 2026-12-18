"""The no-model baselines every fine-tuned model has to beat.

  climatology          Each station's typical wind for that calendar month and
                       UTC hour, from its OWN train-year obs. At STS in summer
                       this beat the raw 0.25° grid by 55° of direction MAE
                       (v1), so it is not a straw man.
  climatology_nearest  The same, borrowed from the NEAREST OTHER TRAINING
                       station. This is the fair bar at held-out stations,
                       which stand in for deployment sites with no record: a
                       model never sees their data, so neither may the
                       baseline. At training stations it shows what a site's
                       own history is worth.
  persistence24        The observed wind 24 h earlier at the same station: a
                       day-ahead forecast from the last observation at that hour.

All are written as point-forecast files (see bench.py) for the val and test
splits, so they go through exactly the same scoring as every model.

    python baselines.py      # -> data/forecasts/*.csv.gz
"""
import csv, math, os, argparse
from bisect import bisect_left
from collections import defaultdict
from datetime import datetime, timedelta

from bench import load_obs, write_points
from norcal import SPLITS, read_stations
from score import MATCH_TOL_MINUTES
from wind import uv_from_wind, wind_from_uv

TARGET_SPLITS = ("val", "test")


def _years(split):
    lo, hi = SPLITS[split]
    return range(lo.year, hi.year + 1)


def _nearest_hour(t: datetime) -> datetime:
    """ASOS reports at :53. The forecast for that report is valid on the hour."""
    return (t + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)


def _target_hours(obs_rows, split):
    """The on-the-hour valid times in a split that have an observation to score.

    Forecasting only these hours keeps the files small. It changes no score,
    because a forecast with no observation is never scored anyway.
    """
    lo, hi = SPLITS[split]
    hours = set()
    for o in obs_rows:
        h = _nearest_hour(datetime.fromisoformat(o["valid_time_utc"]))
        if lo <= h < hi:
            hours.add(h)
    return sorted(hours)


def _clim_table(source, obs_dir):
    """Month x UTC-hour climatology from one station's train-split obs.

    Direction comes from the VECTOR mean of u and v, so 350° and 10° average
    to north, not south. Speed is the SCALAR mean: the vector mean shrinks
    whenever the direction varies, and would bias the speed low.
    """
    lo, hi = SPLITS["train"]
    cell = defaultdict(lambda: [0.0, 0.0, 0.0, 0])  # sum u, sum v, sum speed, n
    for o in load_obs(source, _years("train"), obs_dir):
        t = datetime.fromisoformat(o["valid_time_utc"])
        if not (lo <= t < hi):
            continue
        h = _nearest_hour(t)
        u, v = uv_from_wind(o["speed_ms"], o["dir_deg_from"])
        c = cell[(h.month, h.hour)]
        c[0] += float(u); c[1] += float(v); c[2] += o["speed_ms"]; c[3] += 1

    table = {}
    for key, (su, sv, ss, n) in cell.items():
        _, d = wind_from_uv(su / n, sv / n)
        if not math.isnan(float(d)):
            table[key] = (ss / n, float(d))
    return table


def climatology(station, obs_dir, source=None, model="climatology"):
    """Climatology forecasts at `station`, learned from `source` (default: itself).

    Forecast hours always come from the TARGET station's obs; only the
    climatology itself is borrowed.
    """
    table = _clim_table(source or station, obs_dir)
    rows = []
    for split in TARGET_SPLITS:
        for h in _target_hours(load_obs(station, _years(split), obs_dir), split):
            if (h.month, h.hour) in table:
                spd, d = table[(h.month, h.hour)]
                rows.append({"model": model, "station": station,
                             "init_time_utc": "", "lead_hours": "",
                             "valid_time_utc": h.isoformat(),
                             "speed_ms": round(spd, 3), "dir_deg_from": round(d, 1)})
    return rows


def distance_km(a, b):
    """Great-circle distance between two station rows (haversine)."""
    la1, lo1, la2, lo2 = map(math.radians, (a["lat"], a["lon"], b["lat"], b["lon"]))
    h = (math.sin((la2 - la1) / 2) ** 2
         + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def nearest_train_station(station, stations, obs_dir):
    """The closest OTHER training station that has train-year obs on disk.

    Never a held-out station: borrowing from one would leak held-out data into
    a baseline. Never the station itself: that is plain climatology. Returns
    (source_row, distance_km), or (None, None) if there is no candidate.
    """
    me = next(s for s in stations if s["station"] == station)
    lo, _ = SPLITS["train"]
    cands = [s for s in stations
             if s["role"] == "train" and s["station"] != station
             and os.path.exists(os.path.join(obs_dir, f"{s['station']}_{lo.year}.csv"))]
    if not cands:
        return None, None
    best = min(cands, key=lambda s: distance_km(me, s))
    return best, distance_km(me, best)


def climatology_nearest(station, stations, obs_dir):
    src, _ = nearest_train_station(station, stations, obs_dir)
    if src is None:
        return []
    return climatology(station, obs_dir, source=src["station"], model="climatology_nearest")


def persistence24(station, obs_dir):
    """Forecast for hour T = the observation nearest T - 24 h (within tolerance).

    Calm and variable hours were dropped from the obs, so a calm yesterday
    gives no forecast today. That hour is simply not scored for persistence.
    """
    rows = []
    for split in TARGET_SPLITS:
        lo, _ = SPLITS[split]
        # One day earlier, to cover the first day of the split.
        years = range(lo.year - 1, SPLITS[split][1].year + 1)
        obs = sorted(load_obs(station, years, obs_dir), key=lambda o: o["valid_time_utc"])
        times = [datetime.fromisoformat(o["valid_time_utc"]) for o in obs]
        for h in _target_hours(obs, split):
            init = h - timedelta(hours=24)
            i = bisect_left(times, init)
            best = min((j for j in (i - 1, i) if 0 <= j < len(times)),
                       key=lambda j: abs(times[j] - init), default=None)
            if best is None or abs(times[best] - init) > timedelta(minutes=MATCH_TOL_MINUTES):
                continue
            o = obs[best]
            rows.append({"model": "persistence24", "station": station,
                         "init_time_utc": init.isoformat(), "lead_hours": 24,
                         "valid_time_utc": h.isoformat(),
                         "speed_ms": round(o["speed_ms"], 3),
                         "dir_deg_from": round(o["dir_deg_from"], 1)})
    return rows


def main():
    ap = argparse.ArgumentParser(description="Write the climatology and persistence baselines.")
    ap.add_argument("--stations", default="norcal_stations.csv")
    ap.add_argument("--obs-dir", default="data/obs")
    ap.add_argument("--out-dir", default="data/forecasts")
    args = ap.parse_args()

    stations = read_stations(args.stations)
    ids = [s["station"] for s in stations]
    makers = {
        "climatology": lambda sid: climatology(sid, args.obs_dir),
        "climatology_nearest": lambda sid: climatology_nearest(sid, stations, args.obs_dir),
        "persistence24": lambda sid: persistence24(sid, args.obs_dir),
    }
    for name, fn in makers.items():
        rows = [r for sid in ids for r in fn(sid)]
        path = write_points(rows, f"{args.out_dir}/{name}.csv.gz")
        print(f"{name}: {len(rows)} point forecasts over {len({r['station'] for r in rows})} stations -> {path}")

    # Which station each one borrowed, and how far away. A bad held-out score
    # 60 km across a ridge means something different from one 8 km away.
    path = f"{args.out_dir}/climatology_nearest_sources.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station", "role", "source_station", "distance_km"])
        for s in stations:
            src, d = nearest_train_station(s["station"], stations, args.obs_dir)
            w.writerow([s["station"], s["role"], src["station"] if src else "",
                        f"{d:.1f}" if d is not None else ""])
    print(f"borrowed-station map -> {path}")


if __name__ == "__main__":
    main()
