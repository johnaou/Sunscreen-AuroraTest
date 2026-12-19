"""The calibration floor: per-station ridge regression (MOS) on any model's forecasts.

A fine-tune is only worth its GPU time if it beats a cheap statistical
correction of the SAME model's untuned output. This builds that correction
(Model Output Statistics, Glahn and Lowry 1972) for any point-forecast file:

  direction  ridge from (forecast u, v, climatology u, v) to observed u and v,
             one model per station; direction is read off the predicted vector.
  speed      a separate ridge from (forecast speed, climatology speed) to
             observed speed. Regressing u and v alone would shrink speed:
             the mean of uncertain vectors is shorter than the typical vector.

Training stations get their own coefficients, fitted on the fit split.
Held-out stations have no history by design, so they get ONE pooled model
fitted across all training stations, and their climatology feature is borrowed
from the nearest training station: what you could do at a new site.
Ridge's penalty (lambda) is chosen per model by blocked cross-validation over
months, never by looking at the split being scored.

    python calibrate.py data/forecasts/aurora15/*/*.csv.gz --model aurora15 \
        --fit-split train --apply-split val test
    # -> data/forecasts/aurora15_mos.csv.gz, scored by bench.py like any model
"""
from __future__ import annotations

import argparse, glob
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np

import score
from bench import load_obs, read_points, write_points
from baselines import _clim_table, nearest_train_station
from norcal import SPLITS, LEAD_HOURS, read_stations
from wind import uv_from_wind, wind_from_uv

LAMBDAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4]
MIN_FIT_ROWS = 200  # fewer than this and a station falls back to the pooled model


# ------------------------------------------------------------------ ridge ---

def ridge_fit(X, Y, lam):
    """Closed-form ridge with an unpenalised intercept. Y may have several columns."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    B = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ Yc)
    return mx, my, B


def ridge_predict(model, X):
    mx, my, B = model
    return (X - mx) @ B + my


def choose_lambda(X, Y, groups, lambdas=LAMBDAS):
    """Blocked CV: hold out one group (a calendar month) at a time."""
    uniq = np.unique(groups)
    if len(uniq) < 3:
        return lambdas[len(lambdas) // 2]
    best, best_err = None, np.inf
    for lam in lambdas:
        err = 0.0
        for g in uniq:
            tr, te = groups != g, groups == g
            m = ridge_fit(X[tr], Y[tr], lam)
            err += float(((ridge_predict(m, X[te]) - Y[te]) ** 2).sum())
        if err < best_err:
            best, best_err = lam, err
    return best


# --------------------------------------------------------------- features ---

def clim_uv(station, obs_dir):
    """Month x hour climatology as (u, v, speed), from the station's train years."""
    table = {}
    for key, (spd, d) in _clim_table(station, obs_dir).items():
        u, v = uv_from_wind(spd, d)
        table[key] = (float(u), float(v), spd)
    return table


def features(pairs, clim):
    """Joined pairs -> (X_dir, X_spd, Y_dir, Y_spd, month groups, kept pairs)."""
    Xd, Xs, Yd, Ys, G, kept = [], [], [], [], [], []
    for p in pairs:
        vt = datetime.fromisoformat(p["valid_time_utc"])
        c = clim.get((vt.month, vt.hour))
        if c is None:
            continue
        fu, fv = uv_from_wind(p["fcst_speed_ms"], p["fcst_dir_deg_from"])
        Xd.append([float(fu), float(fv), c[0], c[1]])
        Xs.append([p["fcst_speed_ms"], c[2]])
        if "obs_speed_ms" in p:
            ou, ov = uv_from_wind(p["obs_speed_ms"], p["obs_dir_deg_from"])
            Yd.append([float(ou), float(ov)]); Ys.append([p["obs_speed_ms"]])
        G.append(vt.year * 100 + vt.month)
        kept.append(p)
    return (np.array(Xd), np.array(Xs), np.array(Yd), np.array(Ys), np.array(G), kept)


def _in_split(p, split):
    lo, hi = SPLITS[split]
    return lo <= datetime.fromisoformat(p["valid_time_utc"]) < hi


def _forecast_pairs(points):
    """Point forecasts as pseudo-pairs (forecast side only) for the apply step."""
    return [{"valid_time_utc": p["valid_time_utc"], "lead_hours": p["lead_hours"],
             "fcst_speed_ms": p["speed_ms"], "fcst_dir_deg_from": p["dir_deg_from"],
             "init_time_utc": p["init_time_utc"]} for p in points]


class StationMOS:
    def __init__(self):
        self.dir = self.spd = None
        self.lam = None

    def fit(self, Xd, Xs, Yd, Ys, G):
        self.lam = (choose_lambda(Xd, Yd, G), choose_lambda(Xs, Ys, G))
        self.dir = ridge_fit(Xd, Yd, self.lam[0])
        self.spd = ridge_fit(Xs, Ys, self.lam[1])
        return self

    def predict(self, Xd, Xs):
        uv = ridge_predict(self.dir, Xd)
        spd = np.clip(ridge_predict(self.spd, Xs)[:, 0], 0.0, None)
        _, d = wind_from_uv(uv[:, 0], uv[:, 1])
        return spd, np.nan_to_num(d)


# --------------------------------------------------------------------- run ---

def calibrate(points, stations, fit_split, apply_splits, obs_dir="data/obs", label=None):
    if fit_split in apply_splits:
        raise ValueError("fit split and apply split overlap: that scores the correction on its own training data")
    label = label or (points[0]["model"] + "_mos")
    lead_lo, lead_hi = LEAD_HOURS
    points = [p for p in points if p["lead_hours"] is None or lead_lo <= p["lead_hours"] <= lead_hi]
    by_station = defaultdict(list)
    for p in points:
        by_station[p["station"]].append(p)

    role = {s["station"]: s["role"] for s in stations}
    clims, fits, pooled_parts, report = {}, {}, [], {}
    for sid in sorted(by_station):
        if sid not in role:
            continue
        if role[sid] != "train":
            # Held-out stations stand in for sites with no record, so even the
            # climatology feature must come from elsewhere: the nearest training
            # station, exactly as for the climatology_nearest baseline.
            src, _ = nearest_train_station(sid, stations, obs_dir)
            if src is not None:
                clims[sid] = clim_uv(src["station"], obs_dir)
            else:
                print(f"warning: no training station to borrow climatology from for {sid}; skipped")
            continue  # and they never contribute to fitting
        clims[sid] = clim_uv(sid, obs_dir)
        fit_pts = [p for p in by_station[sid] if _in_split(p, fit_split)]
        lo, hi = SPLITS[fit_split]
        pairs = score.join_obs(fit_pts, load_obs(sid, range(lo.year, hi.year + 1), obs_dir))
        Xd, Xs, Yd, Ys, G, _ = features(pairs, clims[sid])
        if len(Xd) == 0:
            continue
        pooled_parts.append((Xd, Xs, Yd, Ys, G))
        if len(Xd) >= MIN_FIT_ROWS:
            fits[sid] = StationMOS().fit(Xd, Xs, Yd, Ys, G)
            report[sid] = (len(Xd), fits[sid].lam)

    if not pooled_parts:
        raise ValueError(f"no forecast/observation pairs in the fit split '{fit_split}'")
    pooled = StationMOS().fit(*(np.concatenate([p[i] for p in pooled_parts]) for i in range(5)))

    out = []
    for sid, pts in by_station.items():
        if sid not in clims:
            continue
        mos = fits.get(sid, pooled)
        app = [p for p in pts if any(_in_split(p, s) for s in apply_splits)]
        Xd, Xs, _, _, _, kept = features(_forecast_pairs(app), clims[sid])
        if not kept:
            continue
        spd, d = mos.predict(Xd, Xs)
        for k, s_, d_ in zip(kept, spd, d):
            out.append({"model": label, "station": sid, "init_time_utc": k["init_time_utc"],
                        "lead_hours": k["lead_hours"], "valid_time_utc": k["valid_time_utc"],
                        "speed_ms": round(float(s_), 3), "dir_deg_from": round(float(d_), 1)})
    return out, report, pooled


def main():
    ap = argparse.ArgumentParser(description="Per-station ridge MOS on a model's point forecasts.")
    ap.add_argument("forecasts", nargs="+", help="point-forecast files (globs ok)")
    ap.add_argument("--model", help="model name inside the files (default: the only one)")
    ap.add_argument("--fit-split", default="train", choices=list(SPLITS))
    ap.add_argument("--apply-split", nargs="+", default=["val", "test"], choices=list(SPLITS))
    ap.add_argument("--stations", default="norcal_stations.csv")
    ap.add_argument("--obs-dir", default="data/obs")
    ap.add_argument("--out", help="default: data/forecasts/<model>_mos.csv.gz")
    args = ap.parse_args()

    files = sorted({f for pat in args.forecasts for f in (glob.glob(pat) or [pat])})
    pts = [p for f in files for p in read_points(f)]
    models = sorted({p["model"] for p in pts})
    model = args.model or (models[0] if len(models) == 1 else None)
    if model is None:
        raise SystemExit(f"several models in the input ({models}); pick one with --model")
    pts = [p for p in pts if p["model"] == model]

    rows, report, pooled = calibrate(pts, read_stations(args.stations), args.fit_split,
                                     args.apply_split, args.obs_dir)
    out = args.out or f"data/forecasts/{model}_mos.csv.gz"
    write_points(rows, out)
    lams = [lam for _, lam in report.values()]
    print(f"{model}: per-station fits at {len(report)} training stations, pooled fit for the rest "
          f"(pooled lambda dir/speed = {pooled.lam}); median lambda dir "
          f"{np.median([l[0] for l in lams]) if lams else '-'}, speed {np.median([l[1] for l in lams]) if lams else '-'}")
    print(f"wrote {len(rows)} corrected forecasts -> {out}")


if __name__ == "__main__":
    main()
