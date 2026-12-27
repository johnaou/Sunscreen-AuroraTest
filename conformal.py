"""Conformal prediction intervals for 10 m wind speed: does "90 %" mean 90 %?

A point forecast says nothing about how far off it may be. Split conformal
prediction turns any model's errors on a calibration year into an interval
around each new forecast, with a coverage guarantee that does not depend on
the model being right:

    score     s = |observed speed - forecast speed| (forecast height-adjusted
              exactly as score.py does)
    fit       on the calibration split (2025), per station: the threshold q
    interval  [max(0, f - q), f + q] for every forecast f in the test split (2026)

Two rules for q, from the same n calibration scores sorted s(1) <= ... <= s(n):

  split  q = s(k), k = ceil((n + 1)(1 - alpha)). If calibration and test
         errors are exchangeable, coverage >= 1 - alpha on average over
         calibration sets (Vovk et al. 2005; Lei et al. 2018).
  dkw    q = s(k), k = ceil(n (1 - alpha + eps)), eps = sqrt(ln(2/delta) / 2n).
         The Dvoretzky-Kiefer-Wolfowitz bound on the empirical CDF: with
         probability >= 1 - delta over the calibration set, coverage >= 1 - alpha
         for THIS calibration set. The same construction Liu-Schiaffini et al.
         (PNAS 2026, Prop. 1) use to bound false alarms of a tipping-point
         detector, used here to bound misses of a wind interval.

Both guarantees assume the calibration year looks like the test year
(exchangeability). Weather is seasonal and serially correlated, so that is
exactly what is checked here, not assumed: coverage on 2026 is reported by
station group and season, with day-block bootstrap intervals. Thresholds can
also be fitted per (station, season) ("Mondrian" conformal: one calibration
set per category), which restores the guarantee within each season.

Stations: a training station uses its own 2025 errors. Held-out stations
have no history by design, so they get the threshold pooled over all training
stations: an honest test of the interval at a site never seen.

MOS variants (<model>_mos) are skipped: their correction was fitted on 2025,
so their 2025 errors are in-sample and would give intervals that are too narrow.

Sharpness: a 90 % interval as wide as climatology's is worth little. The
table gives the mean width and the interval score (Winkler 1972; Gneiting
and Raftery 2007): width + (2/alpha) x the distance by which the observation
falls outside. Lower is better; it rewards narrow intervals and punishes misses.

    python conformal.py "data/forecasts/aurora15/*/*.csv.gz" "data/forecasts/*.csv.gz" \
        --cal-split val --split test --out-dir reports/test_all
    # -> conformal.md, conformal.csv, fig_conformal.png in the out dir
"""
from __future__ import annotations

import argparse, csv, glob, math, os
from collections import defaultdict

import numpy as np

import bench, score
from norcal import SPLITS, REFERENCE_STATION, read_stations
from report import (GROUPS, GROUP_TITLE, SEASONS, BASELINE_STYLE, _plt, group_pairs,
                    is_variant, marker_of, model_styles, ordered)

ALPHA = 0.10
DELTA = 0.05
MIN_CAL = 100  # fewer calibration scores than this in a cell -> use the pooled threshold
# (rule, by_season, label). The first is the headline method in the figure.
METHODS = [("split", True, "station × season"),
           ("split", False, "station"),
           ("dkw", True, "station × season, DKW")]


# -------------------------------------------------------------- the method ---

def speeds(pairs):
    """(forecast speed at the observation height, observed speed), as arrays."""
    f = np.array([score.adjust_speed(p["fcst_speed_ms"], score.FORECAST_HEIGHT_M, p["obs_height_m"])
                  for p in pairs], dtype=float)
    o = np.array([p["obs_speed_ms"] for p in pairs], dtype=float)
    return f, o


def conformal_quantile(scores, alpha=ALPHA, rule="split", delta=DELTA) -> float:
    """The threshold q from calibration scores. inf if there are too few for the level."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n == 0:
        return math.inf
    if rule == "split":
        k = math.ceil((n + 1) * (1 - alpha))
    elif rule == "dkw":
        eps = math.sqrt(math.log(2 / delta) / (2 * n))
        k = math.ceil(n * (1 - alpha + eps))
    else:
        raise ValueError(f"unknown rule {rule!r}")
    return float(s[k - 1]) if k <= n else math.inf


def cell(p, by_season):
    """The calibration cell of a pair: its station (and season), or the pool."""
    who = p["station"] if p["role"] == "train" else "__pooled__"
    return (who, p["season"]) if by_season else (who,)


def fit(cal_pairs, alpha=ALPHA, rule="split", by_season=True, delta=DELTA) -> dict:
    """{cell: q}. Training stations' scores also form the pooled cells."""
    f, o = speeds(cal_pairs)
    s = np.abs(o - f)
    groups = defaultdict(list)
    for p, si in zip(cal_pairs, s):
        if p["role"] != "train":
            continue  # held-out stations never calibrate anything
        c = cell(p, by_season)
        groups[c].append(si)
        groups[("__pooled__",) + c[1:]].append(si)
    return {c: conformal_quantile(v, alpha, rule, delta) for c, v in groups.items() if len(v) >= MIN_CAL}


def apply(pairs, qs, by_season=True):
    """Intervals for pairs -> (lo, hi, obs). A cell without enough calibration
    data falls back to the pooled threshold for its season."""
    f, o = speeds(pairs)
    q = np.empty(len(pairs))
    for i, p in enumerate(pairs):
        c = cell(p, by_season)
        q[i] = qs.get(c, qs.get(("__pooled__",) + c[1:], math.inf))
    return np.maximum(0.0, f - q), f + q, o


def interval_score(lo, hi, y, alpha=ALPHA):
    """Winkler interval score per case: width + (2/alpha) x miss distance."""
    return (hi - lo) + (2 / alpha) * (np.maximum(0, lo - y) + np.maximum(0, y - hi))


def coverage_ci(covered, days, n_boot=bench.N_BOOT, seed=bench.BOOT_SEED):
    """95 % day-block bootstrap interval on the coverage (errors are correlated within a day)."""
    uniq, day_of = np.unique(np.asarray(days), return_inverse=True)
    hits = np.bincount(day_of, np.asarray(covered, dtype=float), len(uniq))
    cnt = np.bincount(day_of, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boots = hits[idx].sum(1) / cnt[idx].sum(1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def evaluate(cal_pairs, test_pairs, alpha=ALPHA, delta=DELTA) -> list[dict]:
    """Every method x station group x season -> coverage, width, interval score."""
    rows = []
    for rule, by_season, label in METHODS:
        qs = fit(cal_pairs, alpha, rule, by_season, delta)
        for g in GROUPS:
            for s in SEASONS:
                gp = group_pairs(test_pairs, g, s)
                if not gp:
                    continue
                lo, hi, y = apply(gp, qs, by_season)
                ok = np.isfinite(hi)
                if not ok.any():
                    continue
                cov = (y >= lo) & (y <= hi)
                rows.append({"method": label, "rule": rule, "by_season": by_season,
                             "stations": g, "season": s, "n": int(ok.sum()),
                             "coverage": float(cov[ok].mean()),
                             "coverage_ci": coverage_ci(cov[ok], [p["day"] for p, k in zip(gp, ok) if k]),
                             "mean_width": float((hi - lo)[ok].mean()),
                             "interval_score": float(interval_score(lo, hi, y, alpha)[ok].mean()),
                             "no_threshold": int((~ok).sum())})
    return rows


# ------------------------------------------------------------------ output ---

def fig_conformal(rows_by_model, models, styles, alpha, path):
    """Coverage (top) and mean width (bottom) by season, headline method."""
    plt = _plt()
    head = METHODS[0][2]
    fig, axes = plt.subplots(2, len(GROUPS), figsize=(11, 6.2), sharey="row", sharex=True)
    n = len(models)
    for j, g in enumerate(GROUPS):
        for k, m in enumerate(models):
            color, _ = styles[m]
            got = {r["season"]: r for r in rows_by_model[m] if r["method"] == head and r["stations"] == g}
            xs = [i + (k - (n - 1) / 2) * 0.11 for i, s in enumerate(SEASONS) if s in got]
            rs = [got[s] for s in SEASONS if s in got]
            if not rs:
                continue
            cov = np.array([100 * r["coverage"] for r in rs])
            err = np.array([[100 * (r["coverage"] - r["coverage_ci"][0]) for r in rs],
                            [100 * (r["coverage_ci"][1] - r["coverage"]) for r in rs]])
            kw = dict(color=color, mfc="white" if m in BASELINE_STYLE else color, mew=1.4, ms=4.5)
            axes[0, j].errorbar(xs, cov, yerr=err, fmt=marker_of(m), ecolor=color, elinewidth=1.2,
                                capsize=0, label=m, **kw)
            axes[1, j].plot(xs, [r["mean_width"] for r in rs], marker_of(m), linestyle="none", **kw)
        axes[0, j].axhline(100 * (1 - alpha), color="#1f1f1f", lw=1, ls="--", zorder=0)
        axes[0, j].set_title(GROUP_TITLE[g], fontsize=9.5, loc="left", color="#1f1f1f")
        axes[1, j].set_xticks(range(len(SEASONS)), ["All year", "DJF", "MAM", "JJA", "SON"])
    axes[0, 0].set_ylabel(f"Coverage of the {100 * (1 - alpha):.0f} % interval (%)")
    axes[1, 0].set_ylabel("Mean interval width (m/s)\nnarrower is better")
    axes[1, 0].set_ylim(bottom=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(models), 8), bbox_to_anchor=(0.5, 1.03))
    fig.text(0.01, -0.02, f"Thresholds fitted per {head} on the calibration year. Dashed line: the "
             f"{100 * (1 - alpha):.0f} % target. Bars: 95 % day-block bootstrap interval. "
             "Hollow markers: reference baselines.", fontsize=8, color="#5c5c5c")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _pct(r):
    if not r:
        return "–"
    lo, hi = r["coverage_ci"]
    return f"{100 * r['coverage']:.1f} [{100 * lo:.1f}–{100 * hi:.1f}]"


def build(cal_by_model, test_by_model, cal_split, split, out_dir, alpha=ALPHA, delta=DELTA, n_shared=None):
    os.makedirs(out_dir, exist_ok=True)
    models = ordered(test_by_model)
    styles = model_styles(models)
    rows_by_model = {m: evaluate(cal_by_model[m], test_by_model[m], alpha, delta) for m in models}

    keys = ["model", "method", "rule", "by_season", "stations", "season", "n", "coverage",
            "coverage_ci", "mean_width", "interval_score", "no_threshold"]
    with open(os.path.join(out_dir, "conformal.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for m in models:
            for r in rows_by_model[m]:
                w.writerow({"model": m, **r})
    fig_conformal(rows_by_model, models, styles, alpha, os.path.join(out_dir, "fig_conformal.png"))

    get = lambda m, meth, g, s: next((r for r in rows_by_model[m] if r["method"] == meth
                                      and r["stations"] == g and r["season"] == s), None)
    target = f"{100 * (1 - alpha):.0f} %"
    L = [f"# Conformal wind-speed intervals — calibrated on {cal_split}, tested on {split}", "",
         f"A {target} interval around every forecast of 10 m wind speed, from each model's own "
         f"{cal_split} errors (see `conformal.py` for the method). Coverage is the share of {split} "
         f"observations inside their interval: it should be at least {target}. Brackets: 95 % "
         "day-block bootstrap intervals. Width and interval score (m/s): lower is better, "
         "but only once coverage holds.", ""]
    if n_shared:
        L += [f"Common sample: {n_shared:,} station-hours forecast by every model.", ""]
    for g in GROUPS:
        L += [f"## {GROUP_TITLE[g]}, all year", "",
              "| Model | " + " | ".join(f"Coverage, {lab}" for _, _, lab in METHODS)
              + f" | Width ({METHODS[0][2]}) | Interval score | n |",
              "|---|" + "---|" * (len(METHODS) + 3)]
        for m in models:
            h = get(m, METHODS[0][2], g, "all")
            L.append(f"| {m} | " + " | ".join(_pct(get(m, lab, g, "all")) for _, _, lab in METHODS)
                     + (f" | {h['mean_width']:.2f} | {h['interval_score']:.2f} | {h['n']:,} |" if h else " | – | – | – |"))
        L.append("")
    L += [f"## Coverage by season ({METHODS[1][2]} thresholds: one per station, all year)", "",
          "Where a single all-year threshold under- or over-covers, the errors are not exchangeable "
          "across seasons; the per-season thresholds in the first column above are the fix.", "",
          "| Model | Stations | " + " | ".join(SEASONS[1:]) + " |",
          "|---|---|" + "---|" * (len(SEASONS) - 1)]
    for g in GROUPS:
        for m in models:
            L.append(f"| {m} | {g} | " + " | ".join(
                (f"{100 * r['coverage']:.1f}" if (r := get(m, METHODS[1][2], g, s)) else "–")
                for s in SEASONS[1:]) + " |")
    L += ["", "![Coverage and width by season](fig_conformal.png)", "",
          f"DKW rule: δ = {delta}. A cell with fewer than {MIN_CAL} calibration cases uses the "
          "pooled training-station threshold for its season. Full table: `conformal.csv`.", ""]
    path = os.path.join(out_dir, "conformal.md")
    with open(path, "w") as f:
        f.write("\n".join(L))
    readme = os.path.join(out_dir, "README.md")
    if os.path.exists(readme):
        with open(readme) as f:
            has = "conformal.md" in f.read()
        if not has:
            with open(readme, "a") as f:
                f.write(f"\nUncertainty: [conformal {target} wind-speed intervals](conformal.md).\n")
    return path


def main():
    ap = argparse.ArgumentParser(description="Conformal wind-speed intervals: fit on one split, test on another.")
    ap.add_argument("forecasts", nargs="+", help="point-forecast files or glob patterns")
    ap.add_argument("--cal-split", default="val", choices=list(SPLITS))
    ap.add_argument("--split", default="test", choices=list(SPLITS))
    ap.add_argument("--alpha", type=float, default=ALPHA, help="miscoverage: 0.1 -> 90 %% intervals")
    ap.add_argument("--delta", type=float, default=DELTA, help="DKW rule's failure probability")
    ap.add_argument("--stations", default="norcal_stations.csv")
    ap.add_argument("--obs-dir", default="data/obs")
    ap.add_argument("--out-dir", help="default reports/<split>")
    args = ap.parse_args()
    if args.cal_split == args.split:
        raise SystemExit("calibration and test split are the same: coverage would be in-sample")

    paths = set()
    for pat in args.forecasts:
        hits = glob.glob(pat)
        if not hits:
            print(f"note: nothing matches {pat!r}; skipping it")
        paths.update(hits)
    if not paths:
        raise SystemExit("no forecast files")
    paths = sorted(paths)
    stations = read_stations(args.stations)
    test = bench.load_pairs(paths, args.split, stations, args.obs_dir)
    for m in [m for m, ps in test.items() if not ps]:
        print(f"note: {m} has no {args.split} forecasts; skipped")
        del test[m]
    for m in [m for m in test if is_variant(m)]:
        print(f"note: {m} skipped (its correction was fitted on the calibration year)")
        del test[m]
    cal = bench.load_pairs(paths, args.cal_split, stations, args.obs_dir)
    for m in [m for m in test if not cal.get(m)]:
        print(f"note: {m} has no {args.cal_split} forecasts to calibrate on; skipped")
        del test[m]
    if not test:
        raise SystemExit("no model has both calibration and test forecasts")
    n_shared = None
    if len(test) > 1:
        test, n_shared = bench.common_sample(test)
    out = build(cal, test, args.cal_split, args.split, args.out_dir or os.path.join("reports", args.split),
                args.alpha, args.delta, n_shared)
    print(f"{len(test)} models -> {out}")


if __name__ == "__main__":
    main()
