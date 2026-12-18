"""Module 2 -- score an Aurora forecast CSV against canonical observations.

The Healdsburg verification protocol, in one place, so every number the project
reports comes out of the same code. Module 1 (obs.py) supplies the truth rows;
module 0 (wind.py) supplies the vector conversion.

Three conventions are fixed here, deliberately and visibly, because each one
changes the scores and each one is the kind of thing a reviewer will ask about:

  1. Forecasts are valid on the hour; ASOS reports at :53. We match each
     forecast to the NEAREST observation in time, within MATCH_TOL_MINUTES.
  2. Angular differences wrap: 10 deg and 350 deg are 20 deg apart, not 340.
  3. Direction is only scored when the OBSERVED speed clears SPEED_FLOOR_MS.
     A vane in near-calm air is not reporting a wind direction.
"""
import csv, io, math, argparse
from bisect import bisect_left
from datetime import datetime
from statistics import fmean, median

from wind import uv_from_wind


# Aerodynamic roughness length. 0.03 m is the standard value for open, flat
# terrain with low vegetation -- a genuine modelling assumption, not a constant
# of nature, and the main lever if the height adjustment ever looks wrong.
ROUGHNESS_Z0_M = 0.03

# Aurora's 10u/10v are 10 m winds, and so is a standard ASOS anemometer. The
# log law below is therefore the identity for ASOS stations and only does real
# work for a mast reporting at some other height.
FORECAST_HEIGHT_M = 10.0

# Below this, a wind vane is chasing eddies rather than resolving a direction,
# so a direction error computed there measures nothing.
SPEED_FLOOR_MS = 1.0

# Hourly data on both sides, offset by 7 minutes. 30 minutes is wide enough to
# absorb that and narrow enough that a missing hour stays missing rather than
# silently matching its neighbour.
MATCH_TOL_MINUTES = 30.0


def angular_diff(a, b):
    """Signed difference a - b, in degrees, wrapped into [-180, 180).

    The +180 / -180 sandwich is the whole trick: shifting by half a turn before
    the modulo puts the seam at the far side of the circle instead of at 0, so
    the result is the short way round rather than the long way.
    """
    return (a - b + 180.0) % 360.0 - 180.0


def adjust_speed(speed, z_from, z_to):
    """Move a wind speed between measurement heights with the log wind profile.

        u(z) = u* / k * ln(z / z0)

    The friction velocity and von Karman constant cancel in the ratio, leaving
    a pure scale factor. Note this is the neutral-stability form: on a calm
    clear night the real profile is steeper than this and the adjustment will
    under-correct. Worth remembering before trusting a large height jump.

    Equal heights give ln(x)/ln(x), which is exactly 1.0 in floating point, so
    the common ASOS case passes through untouched with no special case.
    """
    return speed * math.log(z_to / ROUGHNESS_Z0_M) / math.log(z_from / ROUGHNESS_Z0_M)


def parse_forecast(text) -> list[dict]:
    """Aurora forecast CSV -> the site-cell rows, typed.

    Unlike parse_asos, this does NOT tolerate bad rows. That file is our own
    output, so a malformed field means the forecast writer has a bug, and
    swallowing it here would hide the bug and quietly shrink the sample.
    """
    rows = []
    for raw in csv.DictReader(io.StringIO(text)):
        # The forecast covers a small box of grid cells; only the one nearest
        # the site is the forecast for the site. Letting a neighbour through
        # would average the site together with terrain it does not share.
        if float(raw["is_site_cell"]) != 1.0:
            continue

        rows.append({
            "model": raw["model"].strip(),
            # float, not int: v1.5's fine_lead_times can be sub-hourly.
            "lead_hours": float(raw["lead_hours"]),
            "valid_time_utc": raw["valid_time_utc"].strip(),
            "lat": float(raw["lat"]),
            "lon": float(raw["lon"]),
            "speed_ms": float(raw["speed_ms"]),
            "dir_deg_from": float(raw["dir_deg_from"]),
        })

    rows.sort(key=lambda r: r["valid_time_utc"])
    return rows


def join_obs(fcst_rows, obs_rows, tol_minutes=MATCH_TOL_MINUTES) -> list[dict]:
    """Pair each forecast with the nearest observation in time.

    The naive join -- matching valid_time_utc for equality -- returns zero rows
    here, silently: Aurora is valid at 01:00:00 and the ASOS report is stamped
    00:53:00. An empty metrics table is a much worse failure than a crash,
    because it looks like a result.

    A forecast with no observation inside the tolerance is dropped rather than
    scored against a distant one.
    """
    # Parse the observation timestamps once and sort them, so each forecast
    # can find its nearest ob by binary search instead of scanning them all.
    # The linear scan was fine for a 48 h window; the NorCal benchmark joins
    # years of hourly data per station, where it would be ~10^8 comparisons.
    obs = sorted(((datetime.fromisoformat(o["valid_time_utc"]), o) for o in obs_rows),
                 key=lambda t: t[0])
    obs_times = [t for t, _ in obs]

    pairs = []
    for f in fcst_rows:
        ft = datetime.fromisoformat(f["valid_time_utc"])

        # The nearest ob is one of the two neighbours of the insertion point.
        # Ties go to the earlier ob, as the old first-wins scan did.
        i = bisect_left(obs_times, ft)
        best_dt, best_ob = None, None
        for j in (i - 1, i):
            if 0 <= j < len(obs):
                minutes = (obs_times[j] - ft).total_seconds() / 60.0
                if best_dt is None or abs(minutes) < abs(best_dt):
                    best_dt, best_ob = minutes, obs[j][1]

        if best_ob is None or abs(best_dt) > tol_minutes:
            continue

        pairs.append({
            # The forecast's valid time is the identity of the pair: it is the
            # instant the forecast claimed to describe.
            "valid_time_utc": f["valid_time_utc"],
            "obs_time_utc": best_ob["valid_time_utc"],
            # Signed, observation minus forecast: negative means the ob was
            # taken before the instant the forecast is valid for.
            "dt_minutes": best_dt,
            "lead_hours": f["lead_hours"],
            "fcst_speed_ms": f["speed_ms"],
            "fcst_dir_deg_from": f["dir_deg_from"],
            "obs_speed_ms": best_ob["speed_ms"],
            "obs_dir_deg_from": best_ob["dir_deg_from"],
            # Carried through so score() knows whether the log law has to fire.
            "obs_height_m": best_ob["height_m"],
        })

    pairs.sort(key=lambda p: p["valid_time_utc"])
    return pairs


def score(pairs) -> dict:
    """Joined pairs -> the Healdsburg metric set."""
    dir_diffs = []      # signed, wrapped, floor applied
    speed_diffs = []    # signed, every matched pair
    sq_vector = 0.0

    for p in pairs:
        # Lift the FORECAST to the height the instrument actually sits at.
        # The observation is the truth and is never modified to fit us.
        fcst_speed = adjust_speed(p["fcst_speed_ms"],
                                  FORECAST_HEIGHT_M, p["obs_height_m"])

        speed_diffs.append(fcst_speed - p["obs_speed_ms"])

        # Direction only where the observed wind was strong enough to have one.
        if p["obs_speed_ms"] >= SPEED_FLOOR_MS:
            dir_diffs.append(angular_diff(p["fcst_dir_deg_from"],
                                          p["obs_dir_deg_from"]))

        # Vector error needs no floor: a calm hour contributes a small error on
        # its own, which is exactly the behaviour we want. Straight back through
        # module 0 rather than re-deriving the trigonometry here.
        fu, fv = uv_from_wind(fcst_speed, p["fcst_dir_deg_from"])
        ou, ov = uv_from_wind(p["obs_speed_ms"], p["obs_dir_deg_from"])
        sq_vector += float(fu - ou) ** 2 + float(fv - ov) ** 2

    return {
        # Report the sample sizes next to the metrics. After module 1's drops
        # and the speed floor, a 48-hour window can be a much smaller n than it
        # looks, and a mean direction error over 6 hours is not a result.
        "n_matched": len(pairs),
        "n_dir_scored": len(dir_diffs),

        "dir_mae": fmean(abs(d) for d in dir_diffs) if dir_diffs else None,
        "dir_median": median([abs(d) for d in dir_diffs]) if dir_diffs else None,
        # Signed on purpose: this is the systematic offset a per-site
        # calibration would remove, and it is invisible once you take abs().
        # (Strictly a circular mean; the plain mean is equivalent while the
        # errors stay well inside +/-90 deg, which is worth re-checking if the
        # spread ever gets large.)
        "dir_bias": fmean(dir_diffs) if dir_diffs else None,

        "speed_bias": fmean(speed_diffs) if speed_diffs else None,
        "speed_mae": fmean(abs(d) for d in speed_diffs) if speed_diffs else None,

        "vector_rmse": math.sqrt(sq_vector / len(pairs)) if pairs else None,
    }


# --------------------------------------------------------------------- i/o --

def read_obs(path) -> list[dict]:
    """Load the canonical CSV that obs.write_obs produced, retyping the numbers."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("lat", "lon", "height_m", "speed_ms", "dir_deg_from"):
            r[k] = float(r[k])
    return rows


PAIR_FIELDS = ["valid_time_utc", "obs_time_utc", "dt_minutes", "lead_hours",
               "fcst_speed_ms", "fcst_dir_deg_from",
               "obs_speed_ms", "obs_dir_deg_from", "obs_height_m"]


def write_pairs(pairs, path):
    """Write the joined rows so a bad score can be traced to the hour that caused it."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PAIR_FIELDS)
        w.writeheader()
        w.writerows(pairs)
    return path


def main():
    p = argparse.ArgumentParser(
        description="Score an Aurora forecast CSV against canonical observations.")
    p.add_argument("forecast", help="forecast CSV from an Aurora test run")
    p.add_argument("obs", help="canonical obs CSV from obs.py")
    p.add_argument("--pairs-out", help="also write the joined rows here for inspection")
    args = p.parse_args()

    with open(args.forecast) as f:
        fcst = parse_forecast(f.read())
    obs = read_obs(args.obs)
    pairs = join_obs(fcst, obs)
    m = score(pairs)

    print(f"\nforecast : {args.forecast}  ({len(fcst)} site-cell rows)")
    print(f"obs      : {args.obs}  ({len(obs)} observations)")
    print(f"matched  : {m['n_matched']} pairs"
          f"   direction-scored: {m['n_dir_scored']}"
          f"  (obs speed >= {SPEED_FLOOR_MS} m/s)\n")

    fmt = lambda v, u: "     --" if v is None else f"{v:7.2f} {u}"
    print(f"  direction MAE     {fmt(m['dir_mae'], 'deg')}")
    print(f"  direction median  {fmt(m['dir_median'], 'deg')}")
    print(f"  direction bias    {fmt(m['dir_bias'], 'deg')}")
    print(f"  speed MAE         {fmt(m['speed_mae'], 'm/s')}")
    print(f"  speed bias        {fmt(m['speed_bias'], 'm/s')}")
    print(f"  vector RMSE       {fmt(m['vector_rmse'], 'm/s')}")

    if args.pairs_out:
        print(f"\nwrote {write_pairs(pairs, args.pairs_out)}")


if __name__ == "__main__":
    main()
