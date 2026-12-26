"""Score any model's NorCal point forecasts on the shared benchmark.

Every model in the comparison -- Aurora, AIFS, a climatology, anything --
writes the same POINT FORECAST file: one row per (station, init, lead).

    model,station,init_time_utc,lead_hours,valid_time_utc,speed_ms,dir_deg_from

lead_hours is blank for a forecast that has no lead (climatology). The file
may be gzipped (.csv.gz). Models interpolate to the station coordinates in
norcal_stations.csv before writing; this module never touches a grid.

    python bench.py data/forecasts/*.csv.gz --split val

Scoring is score.py's Healdsburg protocol, unchanged: the same join, the same
speed floor, the same circular direction error. This module adds only what a
many-station, many-month benchmark needs on top: filtering by split and lead,
grouping by station role and season, and confidence intervals.
"""
import csv, gzip, io, math, os, argparse
from collections import defaultdict
from datetime import datetime

import numpy as np

import score
from norcal import SPLITS, LEAD_HOURS, REFERENCE_STATION, read_stations, split_of
from wind import uv_from_wind

POINT_FIELDS = ["model", "station", "init_time_utc", "lead_hours",
                "valid_time_utc", "speed_ms", "dir_deg_from"]

SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}

# Bootstrap resamples whole UTC days, across all stations at once. Hours within
# a day are nearly the same weather, and so are stations on the same day, so
# resampling single hours would treat ~24 x 66 correlated rows as independent
# and give intervals far too narrow to believe.
N_BOOT = 1000
BOOT_SEED = 0


# ---------------------------------------------------------------------- i/o --

def _open(path, mode, gz=None):
    """Text handle for .csv or .csv.gz. newline='' as the csv module requires.

    gz defaults to the file extension; write_points overrides it because it
    writes to a .tmp name first, which would otherwise come out uncompressed.
    """
    if (path.endswith(".gz") if gz is None else gz):
        return gzip.open(path, mode + "t", newline="")
    return open(path, mode, newline="")


def write_points(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with _open(path + ".tmp", "w", gz=path.endswith(".gz")) as f:
        w = csv.DictWriter(f, fieldnames=POINT_FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(path + ".tmp", path)
    return path


def read_points(path) -> list[dict]:
    """Strict, like score.parse_forecast: these files are our own output."""
    with _open(path, "r") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["lead_hours"] = float(r["lead_hours"]) if r["lead_hours"] != "" else None
        r["speed_ms"] = float(r["speed_ms"])
        r["dir_deg_from"] = float(r["dir_deg_from"])
    return rows


def load_obs(station, years, obs_dir="data/obs") -> list[dict]:
    """Canonical obs for one station, concatenated across years.

    A missing station-year is skipped, not an error: build_obs.py may still be
    running, and the benchmark reports n per group so a thin sample is visible.
    """
    rows = []
    for y in years:
        path = os.path.join(obs_dir, f"{station}_{y}.csv")
        if os.path.exists(path):
            rows.extend(score.read_obs(path))
    return rows


# ------------------------------------------------------------------- join ---

def evaluate(points, split, stations, obs_dir="data/obs", lead_window=LEAD_HOURS):
    """Point forecasts -> joined pairs for one split, tagged for grouping.

    Keeps a forecast only if its VALID time is in the split and its lead is in
    the window (or it has no lead). Pairs carry everything score.score needs,
    plus station, role, season and day.
    """
    lo, hi = SPLITS[split]
    role = {s["station"]: s["role"] for s in stations}
    lead_lo, lead_hi = lead_window

    by_station = defaultdict(list)
    bad = 0
    for p in points:
        if p["station"] not in role:
            continue
        if not (math.isfinite(p["speed_ms"]) and math.isfinite(p["dir_deg_from"])):
            bad += 1  # a broken forecast must not be scored as a calm north wind
            continue
        if p["lead_hours"] is not None and not (lead_lo <= p["lead_hours"] <= lead_hi):
            continue
        vt = datetime.fromisoformat(p["valid_time_utc"])
        if not (lo <= vt < hi):
            continue
        by_station[p["station"]].append(p)

    if bad:
        model = points[0].get("model", "?") if points else "?"
        print(f"WARNING: {model}: skipped {bad} non-finite forecast rows ({bad / len(points):.1%})", flush=True)
    years = range(lo.year, hi.year + 1)
    pairs = []
    for sid, fc in sorted(by_station.items()):
        for pr in score.join_obs(fc, load_obs(sid, years, obs_dir)):
            vt = datetime.fromisoformat(pr["valid_time_utc"])
            pr.update(station=sid, role=role[sid],
                      season=SEASONS[vt.month], day=vt.date().isoformat())
            pairs.append(pr)
    return pairs


# ---------------------------------------------------------------- metrics ---

def _errors(pairs):
    """Per-pair error terms, computed with score.py's own functions.

    Once per pair, so the bootstrap below only has to re-add numbers. The
    headline metrics built from these must equal score.score(pairs) exactly;
    checks/check_04_bench.py holds them to that.
    """
    n = len(pairs)
    dir_err = np.full(n, np.nan)
    spd_err = np.empty(n)
    vec_sq = np.empty(n)
    for i, p in enumerate(pairs):
        fs = score.adjust_speed(p["fcst_speed_ms"], score.FORECAST_HEIGHT_M, p["obs_height_m"])
        spd_err[i] = fs - p["obs_speed_ms"]
        if p["obs_speed_ms"] >= score.SPEED_FLOOR_MS:
            dir_err[i] = score.angular_diff(p["fcst_dir_deg_from"], p["obs_dir_deg_from"])
        fu, fv = uv_from_wind(fs, p["fcst_dir_deg_from"])
        ou, ov = uv_from_wind(p["obs_speed_ms"], p["obs_dir_deg_from"])
        vec_sq[i] = float(fu - ou) ** 2 + float(fv - ov) ** 2
    return dir_err, spd_err, vec_sq


def summarize(pairs, n_boot=N_BOOT, seed=BOOT_SEED) -> dict:
    """score.score's metrics, plus 95 % day-block bootstrap intervals."""
    out = score.score(pairs)
    if not pairs:
        return out

    dir_err, spd_err, vec_sq = _errors(pairs)
    has_dir = ~np.isnan(dir_err)

    # Per-day sums. A bootstrap sample is a multiset of days, so each metric is
    # (sum of the chosen days' sums) / (sum of the chosen days' counts).
    days = sorted({p["day"] for p in pairs})
    idx = {d: k for k, d in enumerate(days)}
    day_of = np.array([idx[p["day"]] for p in pairs])
    D = len(days)
    s_dir = np.bincount(day_of, np.where(has_dir, np.abs(dir_err), 0.0), D)
    n_dir = np.bincount(day_of, has_dir.astype(float), D)
    s_spd = np.bincount(day_of, np.abs(spd_err), D)
    s_vec = np.bincount(day_of, vec_sq, D)
    n_all = np.bincount(day_of, minlength=D).astype(float)

    rng = np.random.default_rng(seed)
    counts = rng.multinomial(D, np.full(D, 1.0 / D), size=n_boot)  # days drawn, with replacement
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = {
            "dir_mae": (counts @ s_dir) / (counts @ n_dir),
            "speed_mae": (counts @ s_spd) / (counts @ n_all),
            "vector_rmse": np.sqrt((counts @ s_vec) / (counts @ n_all)),
        }
    for k, v in boot.items():
        v = v[np.isfinite(v)]
        out[k + "_ci"] = (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else None
    out["n_days"] = D
    return out


def table(pairs_by_model) -> list[dict]:
    """The benchmark table: model x station group x season.

    Station groups: 'train' and 'heldout' stations, and the reference site on
    its own line (it is also inside 'train').
    """
    rows = []
    for model, pairs in pairs_by_model.items():
        groups = {
            "train": [p for p in pairs if p["role"] == "train"],
            "heldout": [p for p in pairs if p["role"] == "heldout"],
            REFERENCE_STATION: [p for p in pairs if p["station"] == REFERENCE_STATION],
        }
        for gname, gp in groups.items():
            for season in ("all", "DJF", "MAM", "JJA", "SON"):
                sp = gp if season == "all" else [p for p in gp if p["season"] == season]
                rows.append({"model": model, "stations": gname, "season": season,
                             **summarize(sp)})
    return rows


def _fmt(m, key, unit):
    v, ci = m.get(key), m.get(key + "_ci")
    if v is None:
        return "--"
    return f"{v:6.1f} {unit} [{ci[0]:.1f}–{ci[1]:.1f}]" if ci else f"{v:6.1f} {unit}"


def load_pairs(paths, split, stations, obs_dir="data/obs") -> dict:
    """Point-forecast files -> {model: pairs}. A model may span many files
    (one per init, as hindcast.py writes) and a file may hold many models."""
    points = defaultdict(list)
    for path in paths:
        for p in read_points(path):
            points[p["model"]].append(p)
    return {m: evaluate(pts, split, stations, obs_dir) for m, pts in sorted(points.items())}


def _key(p):
    return p["station"], datetime.fromisoformat(p["valid_time_utc"])


def common_sample(pairs_by_model):
    """Keep only what EVERY model forecast, so all are scored on the same cases.

    Compare like with like: persistence has no forecast after a calm hour, a
    regional model covers fewer stations, a hindcast may be missing an init;
    without this a model can look better just by skipping hard hours.

    Two levels. Every model is cut to the (station, hour) pairs all of them
    cover. Models that forecast an hour at SEVERAL leads (hindcasts from
    successive inits) are also cut to the (station, hour, lead) triples they
    all share; otherwise a model with more inits on disk would be scored on
    extra lead/hour cases. Models with one forecast per hour (climatology, no
    lead; persistence, always 24 h) match on station-hour only.
    Returns (pairs_by_model, number of shared station-hours).
    """
    multi = [m for m, ps in pairs_by_model.items()
             if len({p["lead_hours"] for p in ps if p["lead_hours"] is not None}) > 1]
    hours = set.intersection(*[{_key(p) for p in ps} for ps in pairs_by_model.values()])
    full = None
    if len(multi) > 1:
        full = set.intersection(*[{_key(p) + (p["lead_hours"],) for p in pairs_by_model[m] if _key(p) in hours}
                                  for m in multi])
        hours = {k[:2] for k in full}
    out = {}
    for m, ps in pairs_by_model.items():
        if full is not None and m in multi:
            out[m] = [p for p in ps if _key(p) + (p["lead_hours"],) in full]
        else:
            out[m] = [p for p in ps if _key(p) in hours]
    return out, len(hours)


def main():
    ap = argparse.ArgumentParser(description="Score point forecasts on the NorCal benchmark.")
    ap.add_argument("forecasts", nargs="+", help="point-forecast CSVs (.csv or .csv.gz)")
    ap.add_argument("--split", default="val", choices=list(SPLITS))
    ap.add_argument("--stations", default="norcal_stations.csv")
    ap.add_argument("--obs-dir", default="data/obs")
    ap.add_argument("--season", default=None, help="print only this season (all, DJF, ...)")
    ap.add_argument("--no-common", dest="common", action="store_false",
                    help="score each model on all its own hours, not the shared sample")
    ap.add_argument("--out", help="also write the full table as CSV")
    args = ap.parse_args()

    stations = read_stations(args.stations)
    pairs_by_model = load_pairs(args.forecasts, args.split, stations, args.obs_dir)
    if args.common and len(pairs_by_model) > 1:
        pairs_by_model, n_shared = common_sample(pairs_by_model)
        print(f"common sample: {n_shared} station-hours forecast by all "
              f"{len(pairs_by_model)} models (--no-common to score each on its own)")

    rows = table(pairs_by_model)
    print(f"\nNorCal benchmark — split={args.split} {SPLITS[args.split][0]:%Y-%m-%d}.."
          f"{SPLITS[args.split][1]:%Y-%m-%d}, leads {LEAD_HOURS[0]}–{LEAD_HOURS[1]} h, "
          f"95 % day-block bootstrap CIs\n")
    print(f"{'model':<21}{'stations':<9}{'season':<7}{'n':>8}  "
          f"{'direction MAE':<26}{'speed MAE':<26}{'vector RMSE':<26}")
    for r in rows:
        if args.season and r["season"] != args.season:
            continue
        print(f"{r['model']:<21}{r['stations']:<9}{r['season']:<7}{r['n_matched']:>8}  "
              f"{_fmt(r, 'dir_mae', '°'):<26}{_fmt(r, 'speed_mae', 'm/s'):<26}"
              f"{_fmt(r, 'vector_rmse', 'm/s'):<26}")

    if args.out:
        keys = ["model", "stations", "season", "n_matched", "n_dir_scored", "n_days",
                "dir_mae", "dir_mae_ci", "dir_median", "dir_bias",
                "speed_mae", "speed_mae_ci", "speed_bias", "vector_rmse", "vector_rmse_ci"]
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
